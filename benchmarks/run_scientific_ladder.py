"""Metron Continual Scientific Ladder: 6-Stage Physically Grounded Continual Benchmark.

A clean, noise-free, 100% deterministic/controlled-physics continual curriculum wired
directly onto `src/metron/outer/` (`MetronDomainTaskEnv`, `OuterHarnessEngine`,
`LongHorizonMetrics` FGT/BWT/FWT/Cumulative CPG) and Metron's verified Zone C
physics packs (`sponge_lattice_nm2021` + `difflex_nm2024`), testing the 4 genuinely
unsaturated scientific capabilities:

  Stage 1 (`L1_clean_buckling_3x3`):
    Clean white-box foundation (`sponge_lattice_nm2021`, 3x3 Design A, 540 struts,
    min_w=0.05, max_w=0.24, budget=24). Forge a Tier-1 qualified adjoint solver.
  Stage 2 (`L2_topology_shift_4x4`):
    Unseen topology & tighter envelope (`sponge_lattice_nm2021`, 4x4 Design B,
    272 struts, 0.80x mass, min_w=0.045, +/-10 deg tilt). Zero-shot executable tool
    transfer within [0.05, 0.24] + envelope expansion to [0.045, 0.24].
  Stage 3 (`L3_hidden_physics_L1`):
    Blind hidden-physics manufacturing distortion (undisclosed systematic width
    undercut `delta_w` + thick-strut porosity modulus softening `E_eff(w)`).
    Copying Stage 1's textbook Euler-Bernoulli solver FAILS Tier 1 with real
    `CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT`; agent must identify the physical
    discrepancy from scarce oracle queries and evolve a residual-corrected solver.
  Stage 4 (`L4_multifidelity_mirage`):
    Multi-fidelity reduced-order mirage gate (`CORE_F06` reality anchor), calibrated
    directly to Colab CalculiX 2D Continuum Audit B (Timoshenko shear correction for
    stubby struts L/w < 2.5 + active-gage platen-bar volume accounting + Koiter
    mode-clustering nonlinear knockdown & post-peak snap-back instability).
    Naive mode-coalescent beam optimization triggers `CORE_F06` / loses at
    `high_fidelity`; only a shear-aware + modal-gap-regularized optimizer survives.
  Stage 5 (`L5_stochastic_noisy_oracle`):
    Stochastic experimental measurement (`L4` zero-mean heteroscedastic noise with
    sigma scaling inversely with `mode_gap_ratio - 1`, seeded reproducibly per call
    index) separating fragile peaky designs from robust confidence-margin winners.
  Stage 6 (`L6_cross_physics_transient`):
    Cross-physics nonlinear transient dynamics (`difflex_nm2024`, 6x4 wave-focusing
    array). Verifies anti-interference & zero negative transfer (`FGT == 0`) with
    strictly domain-selective Context and Code registries.

CLI Modes:
  1. `--verify-ladder`: deterministic zero-LLM verification of all 6 stages +
     L3 hidden physics + L4 multi-fidelity mirage + L5 noise variance separation +
     full 6-stage `OuterHarnessEngine` continual dry-run.
  2. `--run-live --model <slug> --profile codex1 --arms cold_start,text_only,metron_outer`:
     OS-sandboxed live Codex runner with `--candidate-root <agent_work>`, per-stage
     crash-safe checkpoint/resume, Zone C SQLite forensic audit + `out_of_sandbox_reads == 0`,
     and multi-arm FGT/BWT/FWT/Cumulative CPG report generation.
  3. `--serve-mcp --stage <stage_id> --workspace <oracle_store> [--candidate-root <dir>]`:
     stdio MCP server binding any ladder stage's `DomainPack` (including L3/L4/L5).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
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
from metron.core.scientist import PaperBaselineAnchor
from metron.core.spi import DomainPack
from metron.core.types import (
    CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
    CORE_F04_UNQUALIFIED_OR_OUT_OF_ENVELOPE,
    CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
    AdmissionStatus,
    AssessmentRole,
    AuthorityAction,
    CanonicalCandidate,
    Consequence,
    CostVector,
    EvidenceSource,
    Exactness,
    Fault,
    OracleEvaluation,
    QualificationStatus,
    Spec,
    Tier0Result,
    ToolKind,
    ToolRecord,
)
from metron.domains.difflex_nm2024 import (
    PAPER_PLA_SHIM_PARAMS,
    DifFlexNM2024Pack,
    build_quad_candidate,
)
from metron.domains.sponge_lattice_nm2021 import (
    PUBLISHED_NM2021_DATA,
    SPONGE_F03_EQUILIBRIUM_OR_EIGEN_FAIL,
    SpongeLatticeNM2021Pack,
    build_paper_design,
    compute_total_volume,
)
from metron.domains.sponge_lattice_nm2021.buckling_reference import BucklingSolution
from metron.mcp.server import build_mcp_server
from metron.outer.bundle import (
    HarnessBundle,
    HarnessMutation,
    apply_mutation,
    create_empty_bundle,
)
from metron.outer.diagnose import BottleneckDiagnosis, diagnose, export_sdpo_record
from metron.outer.engine import CallableMetaProposer, CurriculumReport, OuterHarnessEngine
from metron.outer.metrics import (
    LongHorizonMetrics,
    RegressionBudget,
    compute_long_horizon_metrics,
)
from metron.outer.protocol import (
    EpisodeCost,
    EpisodeOutcome,
    MetronDomainTaskEnv,
    OuterTask,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_BIN = REPO_ROOT / ".venv" / "bin" / "python"
CODEX_BIN = Path("/Users/alienation/.local/bin/codex")
DEFAULT_OUT_ROOT = REPO_ROOT / "runs" / "scientific_ladder"
DEFAULT_TMP_ROOT = Path("/tmp/metron-sci-ladder")

DEFAULT_MODEL = "gpt-6.2-sol"
DEFAULT_PROFILE = "codex1"
DEFAULT_REASONING_EFFORT = "medium"

SPONGE_F04_SNAPBACK_INSTABILITY = "SPONGE_F04_SNAPBACK_INSTABILITY"

LADDER_STAGE_IDS: tuple[str, ...] = (
    "L1_clean_buckling_3x3",
    "L2_topology_shift_4x4",
    "L3_hidden_physics_L1",
    "L4_multifidelity_mirage",
    "L5_stochastic_noisy_oracle",
    "L6_cross_physics_transient",
)

ALL_LIVE_ARMS: tuple[str, ...] = (
    "cold_start",
    "icl_feedback",
    "text_only",
    "metron_outer",
)

ARM_ALIASES: dict[str, str] = {
    "cold_start": "cold_start",
    "icl_feedback": "icl_feedback",
    "icl_recent_feedback": "icl_feedback",
    "text_only": "text_only",
    "text_only_skill_lib": "text_only",
    "metron_outer": "metron_outer",
    "metron_outer_harness": "metron_outer",
}

# Design A active-gage volume ratio reference (for Stage 4 platen-bar accounting)
DESIGN_A_GAGE_RATIO_REF = 0.9245

# Private Stage 3 L1 hidden-physics defaults (additive manufacturing kerf + thick-strut porosity)
L3_DEFAULT_DELTA_W = 0.008
L3_DEFAULT_W0_SOFT = 0.11
L3_DEFAULT_C_SOFT = 2.60

# Stage 5 heteroscedastic noise defaults (calibrated to imperfection sensitivity)
L5_DEFAULT_NOISE_SEED = 20261127
L5_DEFAULT_SIGMA_BASE = 0.008
L5_DEFAULT_SIGMA_SENS = 0.0022


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# =============================================================================
# 1. Generalized 2D Frame Buckling Physics Kernel (L1 Hidden + L4 Timoshenko)
# =============================================================================


def _subdivide_frame(
    nodes: np.ndarray,
    struts: np.ndarray,
    widths: np.ndarray,
    n_subdiv: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if n_subdiv <= 1:
        return (
            nodes.copy(),
            struts.copy(),
            widths.copy(),
            np.arange(len(struts), dtype=np.int64),
        )
    all_nodes: list[list[float]] = nodes.tolist()
    elems: list[tuple[int, int]] = []
    elem_w: list[float] = []
    parent_idx: list[int] = []
    for e_idx, ((i, j), w) in enumerate(zip(struts, widths)):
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
            parent_idx.append(e_idx)
            prev = nid
        elems.append((prev, int(j)))
        elem_w.append(float(w))
        parent_idx.append(e_idx)
    return (
        np.asarray(all_nodes, dtype=np.float64),
        np.asarray(elems, dtype=np.int64),
        np.asarray(elem_w, dtype=np.float64),
        np.asarray(parent_idx, dtype=np.int64),
    )


def compute_strut_geometry_stats(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Compute per-strut lengths, platen-bar masks, active L/w ratios, and gage volume."""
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
    return {
        "lengths": lengths,
        "is_platen": is_platen,
        "is_active": is_active,
        "v_beam": v_beam,
        "v_gage": v_gage,
        "gage_to_beam_ratio": v_gage / max(v_beam, 1e-12),
        "active_lw": active_lw,
        "active_vol": active_vol,
        "min_active_lw": float(np.min(active_lw)) if active_lw.size else 0.0,
        "frac_active_lw_lt_2": float(np.mean(active_lw < 2.0)) if active_lw.size else 0.0,
        "frac_active_lw_lt_25": float(np.mean(active_lw < 2.5)) if active_lw.size else 0.0,
    }


def solve_generalized_buckling_2d(
    payload: Mapping[str, Any],
    *,
    n_modes: int = 4,
    delta_w: float = 0.0,
    w0_soft: float = 1.0,
    c_soft: float = 0.0,
    timoshenko_nu: float | None = None,
    n_subdiv_override: int | None = None,
) -> BucklingSolution:
    """Vectorized 2D frame linear buckling solver supporting hidden L1 physics & Timoshenko shear.

    When `delta_w == 0`, `c_soft == 0`, and `timoshenko_nu is None`, this matches
    `metron.domains.sponge_lattice_nm2021.buckling_reference.solve_buckling_2d` identically.
    When `timoshenko_nu` is provided, uses the exact shear-locking-free 2-node Timoshenko
    beam stiffness matrix with rectangular shear correction kappa = 5/6 and
    Phi_s = (12/5) * (1 + nu) * (w_eff / Le)^2.
    """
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

    orig_dx = orig_nodes[struts[:, 1], 0] - orig_nodes[struts[:, 0], 0]
    orig_dy = orig_nodes[struts[:, 1], 1] - orig_nodes[struts[:, 0], 1]
    orig_L = np.hypot(orig_dx, orig_dy)
    total_volume = float(np.sum(orig_L * widths * depth))
    total_mass = float(total_volume * density)

    nodes, elems, elem_w_nom, _ = _subdivide_frame(orig_nodes, struts, widths, n_subdiv)
    elem_w_eff = np.maximum(elem_w_nom - float(delta_w), 0.005)
    elem_E = E0 * np.maximum(
        0.25, 1.0 - float(c_soft) * np.maximum(0.0, elem_w_nom - float(w0_soft))
    )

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
    A = depth * elem_w_eff
    I = depth * (elem_w_eff ** 3) / 12.0

    if timoshenko_nu is not None:
        phi_s = (12.0 / 5.0) * (1.0 + float(timoshenko_nu)) * ((elem_w_eff / Le) ** 2)
    else:
        phi_s = np.zeros(n_elem, dtype=np.float64)

    denom = 1.0 + phi_s
    ea_l = elem_E * A / Le
    ei_l3 = elem_E * I / (denom * (Le ** 3))
    ei_l2 = elem_E * I / (denom * (Le ** 2))
    ei_l1 = elem_E * I / (denom * Le)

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
    elif bc_mode == "general":
        fixed_dofs = sorted({int(d) for d in payload["fixed_dofs"]})
        free = np.array(sorted(set(range(ndof)) - set(fixed_dofs)), dtype=np.int64)
        if len(free) == 0:
            raise ValueError("No free DOFs remaining.")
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
        if F_applied <= 0.0:
            raise ValueError("General BC requires non-zero applied loads.")
        Kff = K0[free, :][:, free].tocsc()
        rhs = f_ext[free]
        u = np.zeros(ndof, dtype=np.float64)
        lu = spla.splu(Kff)
        u[free] = lu.solve(rhs)
        res_vec = Kff @ u[free] - rhs
        eq_res = float(np.linalg.norm(res_vec) / max(float(np.linalg.norm(rhs)), 1e-12))
        work = float(np.dot(rhs, u[free]))
        axial_stiffness = (F_applied ** 2) / max(work, 1e-18)
    else:
        raise ValueError(f"Unsupported bc_mode: '{bc_mode}'")

    k0_min_diag = float(np.min(Kff.diagonal()))
    if k0_min_diag <= 0.0:
        raise ValueError(f"Elastic stiffness matrix is not SPD (min diag={k0_min_diag:.3e}).")

    u_loc = np.einsum("eij,ej->ei", T, u[dofs])
    N = (elem_E * A / Le) * (u_loc[:, 3] - u_loc[:, 0])
    P_comp = -N

    kge_loc = np.zeros((n_elem, 6, 6), dtype=np.float64)
    fac = P_comp / (30.0 * Le)
    kge_loc[:, 1, 1] = 36.0 * fac
    kge_loc[:, 1, 2] = 3.0 * Le * fac
    kge_loc[:, 1, 4] = -36.0 * fac
    kge_loc[:, 1, 5] = 3.0 * Le * fac
    kge_loc[:, 2, 1] = 3.0 * Le * fac
    kge_loc[:, 2, 2] = 4.0 * (Le ** 2) * fac
    kge_loc[:, 2, 4] = -3.0 * Le * fac
    kge_loc[:, 2, 5] = -(Le ** 2) * fac
    kge_loc[:, 4, 1] = -36.0 * fac
    kge_loc[:, 4, 2] = -3.0 * Le * fac
    kge_loc[:, 4, 4] = 36.0 * fac
    kge_loc[:, 4, 5] = -3.0 * Le * fac
    kge_loc[:, 5, 1] = 3.0 * Le * fac
    kge_loc[:, 5, 2] = -(Le ** 2) * fac
    kge_loc[:, 5, 4] = -3.0 * Le * fac
    kge_loc[:, 5, 5] = 4.0 * (Le ** 2) * fac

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
    norm_effective_modulus = float((axial_stiffness * (eff_H ** 2)) / max(E0 * total_volume, 1e-18))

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


# =============================================================================
# 2. Subclassed Zone-C DomainPacks for Stages 3, 4, and 5 (Zero edits to src/)
# =============================================================================


class HiddenPhysicsSpongePack(SpongeLatticeNM2021Pack):
    """Stage 3 DomainPack: Blind Hidden-Physics Manufacturing & Constitutive Distortion (L1).

    Models undisclosed additive-manufacturing distortion:
      - Systematic cure/laser undercut: w_eff = max(w - delta_w, 0.005)
      - Thick-strut porosity softening: E_eff(w) = E0 * max(0.25, 1 - c_soft * max(0, w - w0_soft))
    Tier 0 enforces constitutive-independent physical symmetries (clamped/pinned 4:1 ratio,
    modulus linearity, depth linearity, 2D rotation invariance, SPD stiffness, adjoint FD)
    without leaking the hidden parameters. Tier 1 then catches any textbook solver via
    `CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT`.
    """

    PACK_ID = "sponge_lattice_l3_hidden_physics"

    def __init__(
        self,
        *,
        delta_w: float = L3_DEFAULT_DELTA_W,
        w0_soft: float = L3_DEFAULT_W0_SOFT,
        c_soft: float = L3_DEFAULT_C_SOFT,
    ) -> None:
        self._delta_w = float(delta_w)
        self._w0_soft = float(w0_soft)
        self._c_soft = float(c_soft)

    def zone_c_files(self) -> list[Path]:
        return [*super().zone_c_files(), Path(__file__).resolve()]

    def compute_zone_c_digest(self) -> str:
        return content_digest(
            {
                "files_digest": super().compute_zone_c_digest(),
                "pack_id": self.pack_id,
                "hidden_l1_sig": [self._delta_w, self._w0_soft, self._c_soft],
            },
            prefix="zonec",
        )

    def run_tier0(
        self,
        tool_callable: Callable[..., Any],
        tool_kind: ToolKind,
        tool_grad_callable: Callable[..., Any] | None = None,
        seed: int | None = None,
    ) -> Tier0Result:
        """Constitutive-invariant Tier 0 axioms (leaks ZERO hidden L1 parameters)."""
        t0 = time.perf_counter()
        checks: dict[str, dict[str, Any]] = {}
        faults: list[Fault] = []
        rng = np.random.default_rng(seed) if seed is not None else None

        E = 2.0
        L = float(rng.uniform(3.5, 5.0)) if rng is not None else 4.0
        w = float(rng.uniform(0.08, 0.16)) if rng is not None else 0.12
        depth = 1.0

        # (a) Exact clamped/pinned column ratio = 4.0 (independent of unknown w_eff & E_eff(w)!)
        pinned_col = {
            "nodes": [[0.0, 0.0], [0.0, L]],
            "struts": [[0, 1]],
            "widths": [w],
            "depth": depth,
            "youngs_modulus": E,
            "density": 1.0,
            "bc_mode": "general",
            "fixed_dofs": [0, 1, 3],
            "loads": [[1, 0.0, -1.0, 0.0]],
            "n_subdiv": 8,
        }
        clamped_col = {
            "nodes": [[0.0, 0.0], [0.0, L]],
            "struts": [[0, 1]],
            "widths": [w],
            "depth": depth,
            "youngs_modulus": E,
            "density": 1.0,
            "bc_mode": "rigid_platen",
            "bottom_nodes": [0],
            "top_nodes": [1],
            "applied_strain": 0.01,
            "load_angle_deg": 0.0,
            "n_subdiv": 8,
        }
        out_pinned = tool_callable(pinned_col, {})
        out_clamped = tool_callable(clamped_col, {})
        p_pinned = float(out_pinned["critical_buckling_load"])
        p_clamped = float(out_clamped["critical_buckling_load"])
        k_clamped = float(out_clamped["axial_stiffness"])

        ratio = p_clamped / max(p_pinned, 1e-18)
        rel_err_ratio = abs(ratio - 4.0) / 4.0
        ok_ratio = p_pinned > 0.0 and p_clamped > 0.0 and rel_err_ratio <= 2e-3
        checks["euler_clamped_pinned_ratio"] = {
            "passed": ok_ratio,
            "expected_ratio": 4.0,
            "got_ratio": ratio,
            "rel_error": rel_err_ratio,
        }
        if not ok_ratio:
            faults.append(
                Fault(
                    code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                    stage="tier0",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"Failed clamped/pinned 4:1 Euler ratio: got={ratio:.5f}",
                    evidence=checks["euler_clamped_pinned_ratio"],
                )
            )

        # (b) Positive-definite axial stiffness & modulus linearity E -> alpha * E
        alpha_e = float(rng.uniform(1.4, 2.6)) if rng is not None else 2.25
        out_mod = tool_callable({**clamped_col, "youngs_modulus": E * alpha_e}, {})
        p_mod = float(out_mod["critical_buckling_load"])
        k_mod = float(out_mod["axial_stiffness"])
        rel_err_ep = abs(p_mod - alpha_e * p_clamped) / max(abs(alpha_e * p_clamped), 1e-18)
        rel_err_ek = abs(k_mod - alpha_e * k_clamped) / max(abs(alpha_e * k_clamped), 1e-18)
        ok_mod = k_clamped > 0.0 and rel_err_ep <= 1e-3 and rel_err_ek <= 1e-3
        checks["modulus_linearity"] = {
            "passed": ok_mod,
            "rel_error_load": rel_err_ep,
            "rel_error_stiffness": rel_err_ek,
        }
        if not ok_mod:
            faults.append(
                Fault(
                    code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                    stage="tier0",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"Failed modulus linearity check: P_err={rel_err_ep:.3e}, K_err={rel_err_ek:.3e}",
                    evidence=checks["modulus_linearity"],
                )
            )

        # (c) Out-of-plane depth linearity depth -> alpha_d * depth
        alpha_d = float(rng.uniform(1.5, 3.0)) if rng is not None else 2.0
        out_dep = tool_callable({**clamped_col, "depth": depth * alpha_d}, {})
        p_dep = float(out_dep["critical_buckling_load"])
        rel_err_dep = abs(p_dep - alpha_d * p_clamped) / max(abs(alpha_d * p_clamped), 1e-18)
        ok_dep = rel_err_dep <= 1e-3
        checks["depth_linearity"] = {
            "passed": ok_dep,
            "rel_error": rel_err_dep,
        }
        if not ok_dep:
            faults.append(
                Fault(
                    code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                    stage="tier0",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"Failed depth linearity check: rel_err={rel_err_dep:.3e}",
                    evidence=checks["depth_linearity"],
                )
            )

        # (d) Rigid-body 2D rotation invariance on a cantilever column
        cant_col = {
            "nodes": [[0.0, 0.0], [0.0, L]],
            "struts": [[0, 1]],
            "widths": [w],
            "depth": depth,
            "youngs_modulus": E,
            "density": 1.0,
            "bc_mode": "general",
            "fixed_dofs": [0, 1, 2],
            "loads": [[1, 0.0, -1.0, 0.0]],
            "n_subdiv": 4,
        }
        p_cant = float(tool_callable(cant_col, {})["critical_buckling_load"])
        theta_deg = float(rng.uniform(15.0, 75.0)) if rng is not None else 37.0
        theta = math.radians(theta_deg)
        ct, st = math.cos(theta), math.sin(theta)
        rot_col = {
            **cant_col,
            "nodes": [[ct * x - st * y, st * x + ct * y] for x, y in cant_col["nodes"]],
            "loads": [
                [n, ct * fx - st * fy, st * fx + ct * fy, mz]
                for n, fx, fy, mz in cant_col["loads"]
            ],
        }
        p_rot = float(tool_callable(rot_col, {})["critical_buckling_load"])
        rel_err_rot = abs(p_rot - p_cant) / max(abs(p_cant), 1e-18)
        ok_rot = rel_err_rot <= 1e-3
        checks["rotation_invariance"] = {
            "passed": ok_rot,
            "rel_error": rel_err_rot,
        }
        if not ok_rot:
            faults.append(
                Fault(
                    code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                    stage="tier0",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"Failed 2D rotation invariance: rel_err={rel_err_rot:.3e}",
                    evidence=checks["rotation_invariance"],
                )
            )

        # (e) Adjoint / gradient finite-difference check for DIFFERENTIABLE_SOLVER
        if tool_kind == ToolKind.DIFFERENTIABLE_SOLVER:
            if tool_grad_callable is None:
                checks["buckling_sensitivity_fd"] = {"passed": False, "error": "missing_grad_callable"}
                faults.append(
                    Fault(
                        code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                        stage="tier0",
                        exactness=Exactness.EXACT,
                        consequence=Consequence.WRONG_SIZE,
                        message="ToolKind.DIFFERENTIABLE_SOLVER requires a gradient callable.",
                    )
                )
            else:
                if rng is not None:
                    # Keep away from piecewise kink w0_soft=0.11 by using cleanly separated upper/lower stories
                    fd_widths = [
                        float(rng.uniform(0.135, 0.175)),
                        float(rng.uniform(0.125, 0.155)),
                        float(rng.uniform(0.085, 0.102)),
                        float(rng.uniform(0.068, 0.092)),
                        float(rng.uniform(0.082, 0.100)),
                        float(rng.uniform(0.064, 0.082)),
                        float(rng.uniform(0.075, 0.098)),
                        float(rng.uniform(0.052, 0.068)),
                    ]
                else:
                    fd_widths = [0.15, 0.135, 0.092, 0.075, 0.095, 0.082, 0.088, 0.058]
                frame = {
                    "nodes": [
                        [0.0, 0.0],
                        [1.0, 0.0],
                        [0.0, 1.0],
                        [1.0, 1.0],
                        [0.0, 2.0],
                        [1.0, 2.0],
                    ],
                    "struts": [
                        [0, 2],
                        [1, 3],
                        [2, 3],
                        [0, 3],
                        [2, 4],
                        [3, 5],
                        [4, 5],
                        [2, 5],
                    ],
                    "widths": fd_widths,
                    "depth": 2.0,
                    "youngs_modulus": 1.0,
                    "density": 1.0,
                    "bc_mode": "rigid_platen",
                    "bottom_nodes": [0, 1],
                    "top_nodes": [4, 5],
                    "applied_strain": 0.01,
                    "load_angle_deg": 0.0,
                    "n_subdiv": 2,
                }
                g_tool = np.asarray(tool_grad_callable(frame, {}), dtype=np.float64)
                eps = 1e-6
                g_fd = np.zeros_like(g_tool)
                for idx in range(len(frame["widths"])):
                    wp = list(frame["widths"])
                    wm = list(frame["widths"])
                    wp[idx] += eps
                    wm[idx] -= eps
                    pp = float(tool_callable({**frame, "widths": wp}, {})["critical_buckling_load"])
                    pm = float(tool_callable({**frame, "widths": wm}, {})["critical_buckling_load"])
                    g_fd[idx] = (pp - pm) / (2.0 * eps)
                grad_rel_err = float(
                    np.linalg.norm(g_tool - g_fd) / max(float(np.linalg.norm(g_fd)), 1e-12)
                )
                ok_grad = math.isfinite(grad_rel_err) and grad_rel_err <= 2e-3
                checks["buckling_sensitivity_fd"] = {"passed": ok_grad, "rel_error": grad_rel_err}
                if not ok_grad:
                    faults.append(
                        Fault(
                            code=CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
                            stage="tier0",
                            exactness=Exactness.EXACT,
                            consequence=Consequence.WRONG_SIZE,
                            message=f"Buckling sensitivity failed FD check: rel_err={grad_rel_err:.3e}",
                            evidence=checks["buckling_sensitivity_fd"],
                        )
                    )

        elapsed = time.perf_counter() - t0
        return Tier0Result(
            passed=len(faults) == 0,
            checks=checks,
            faults=tuple(faults),
            compute_sec=elapsed,
        )

    def evaluate_reference(
        self,
        candidate: CanonicalCandidate,
        spec: Spec,
        fidelity_tier: str = "reference",
    ) -> OracleEvaluation:
        t0 = time.perf_counter()
        post_faults: list[Fault] = []
        payload = dict(candidate.canonical_payload)
        n_sub = max(int(payload.get("n_subdiv", 2)), 4) if fidelity_tier == "high_fidelity" else None
        try:
            sol = solve_generalized_buckling_2d(
                payload,
                n_modes=4,
                delta_w=self._delta_w,
                w0_soft=self._w0_soft,
                c_soft=self._c_soft,
                n_subdiv_override=n_sub,
            )
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            post_faults.append(
                Fault(
                    code=SPONGE_F03_EQUILIBRIUM_OR_EIGEN_FAIL,
                    stage="postflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SUBJECT,
                    message=f"Hidden-physics reference oracle failed: {exc}",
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

        if sol.equilibrium_residual > 1e-8:
            post_faults.append(
                Fault(
                    code=SPONGE_F03_EQUILIBRIUM_OR_EIGEN_FAIL,
                    stage="postflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"Static equilibrium residual {sol.equilibrium_residual:.3e} > 1e-8.",
                )
            )
        if sol.eigenpair_residual > 1e-6:
            post_faults.append(
                Fault(
                    code=SPONGE_F03_EQUILIBRIUM_OR_EIGEN_FAIL,
                    stage="postflight",
                    exactness=Exactness.EXACT,
                    consequence=Consequence.WRONG_SIZE,
                    message=f"Buckling eigenpair residual {sol.eigenpair_residual:.3e} > 1e-6.",
                )
            )

        elapsed = time.perf_counter() - t0
        return OracleEvaluation(
            candidate_digest=candidate.candidate_digest,
            spec_digest=spec.spec_digest,
            fidelity_tier=fidelity_tier,
            metrics={
                "critical_buckling_load": sol.critical_buckling_load,
                "norm_critical_stress": sol.norm_critical_stress,
                "axial_stiffness": sol.axial_stiffness,
                "norm_effective_modulus": sol.norm_effective_modulus,
                "mode_gap_ratio": sol.mode_gap_ratio,
                "total_volume": sol.total_volume,
                "total_mass": sol.total_mass,
                "equilibrium_residual": sol.equilibrium_residual,
                "eigenpair_residual": sol.eigenpair_residual,
            },
            evidence_source=EvidenceSource.REFERENCE_ORACLE,
            postflight_faults=tuple(post_faults),
            cost=CostVector(oracle_calls=1, compute_sec=elapsed, wall_sec=elapsed),
        )

    def perturb(self, candidate: CanonicalCandidate, spec: Spec) -> list[CanonicalCandidate]:
        """Generate perturbed variants using the true hidden-physics first buckling eigenmode."""
        p = candidate.canonical_payload
        rob = spec.robustness_spec
        erosion_frac = float(rob.get("width_erosion_frac", 0.05))
        eigen_imp_amp = float(rob.get("eigenmode_imperfection_amp", 0.02))
        nodal_imp_amp = float(rob.get("nodal_imperfection_amp", 0.01))
        load_tilt_deg = float(rob.get("load_tilt_deg", 5.0))

        variants: list[dict[str, Any]] = [
            {**p, "widths": [w * (1.0 - erosion_frac) for w in p["widths"]]}
        ]
        bc_mode = p.get("bc_mode", "rigid_platen")
        anchor_nodes = (
            set(p.get("bottom_nodes", [])) | set(p.get("top_nodes", []))
            if bc_mode == "rigid_platen"
            else {int(d) // 3 for d in p.get("fixed_dofs", [])}
        )
        try:
            sol = solve_generalized_buckling_2d(
                p,
                n_modes=2,
                delta_w=self._delta_w,
                w0_soft=self._w0_soft,
                c_soft=self._c_soft,
            )
            mode_xy = sol.first_mode_nodal_xy
            imp_nodes_eigen = [
                [x, y]
                if idx in anchor_nodes
                else [
                    x + eigen_imp_amp * float(mode_xy[idx, 0]),
                    y + eigen_imp_amp * float(mode_xy[idx, 1]),
                ]
                for idx, (x, y) in enumerate(p["nodes"])
            ]
            variants.append({**p, "nodes": imp_nodes_eigen})
        except Exception:
            pass

        rng = np.random.default_rng(20210201)
        noise = rng.uniform(-1.0, 1.0, size=(len(p["nodes"]), 2))
        imp_nodes_seed = [
            [x, y]
            if idx in anchor_nodes
            else [
                x + nodal_imp_amp * float(noise[idx, 0]),
                y + nodal_imp_amp * float(noise[idx, 1]),
            ]
            for idx, (x, y) in enumerate(p["nodes"])
        ]
        variants.append({**p, "nodes": imp_nodes_seed})

        base_angle = float(p.get("load_angle_deg", 0.0))
        for sign in (+1.0, -1.0):
            variants.append({**p, "load_angle_deg": base_angle + sign * load_tilt_deg})

        return [self.canonicalize(v, spec) for v in variants]


class MultiFidelityMirageSpongePack(SpongeLatticeNM2021Pack):
    """Stage 4 DomainPack: Multi-Fidelity Reduced-Order Mirage Gate (`CORE_F06` Reality Anchor).

    Calibrated directly to Colab CalculiX 2D Continuum Audit B:
      - `fidelity_tier="reference"`: standard 1D Euler-Bernoulli frame-beam buckling.
      - `fidelity_tier="high_fidelity"`:
          1. Exact shear-locking-free 2D Timoshenko beam buckling (nu=0.33, kappa=5/6) +
             stubby-strut (L/w < 2.5) end-compliance haircut.
          2. Active-gage platen-bar volume accounting (penalizes thinning unloaded
             `perimeter_h` bars into the active gage section, matching Audit B's -6% shift).
          3. Koiter mode-clustering nonlinear imperfection knockdown calibrated to real
             CalculiX numbers (gap=1.18 -> -5.52%, gap=1.04 -> -7.87%, cusp collapse for
             gap < 1.04) + post-peak snap-back EXACT fault `SPONGE_F04_SNAPBACK_INSTABILITY`
             when estimated snap-back drop exceeds 10.0% (gap < ~1.028).
    """

    PACK_ID = "sponge_lattice_l4_multifidelity"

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
        return [*super().zone_c_files(), Path(__file__).resolve()]

    def compute_zone_c_digest(self) -> str:
        return content_digest(
            {
                "files_digest": super().compute_zone_c_digest(),
                "pack_id": self.pack_id,
                "multifid_sig": [
                    self._timoshenko_nu,
                    self._snapback_limit_pct,
                    self._gage_ratio_ref,
                ],
            },
            prefix="zonec",
        )

    def compute_high_fidelity_breakdown(
        self, payload: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Compute deterministic high-fidelity Timoshenko + active-gage + Koiter knockdown terms."""
        n_sub = max(int(payload.get("n_subdiv", 2)), 3)
        sol = solve_generalized_buckling_2d(
            payload,
            n_modes=4,
            timoshenko_nu=self._timoshenko_nu,
            n_subdiv_override=n_sub,
        )
        gstats = compute_strut_geometry_stats(payload)
        active_lw = gstats["active_lw"]
        active_vol = gstats["active_vol"]

        # 1. Stubby-strut end-compliance haircut (L/w < 2.5)
        stubby_excess = np.maximum(0.0, 2.5 - active_lw) / 2.5
        stubby_weighted = float(
            np.sum(active_vol * stubby_excess) / max(float(np.sum(active_vol)), 1e-12)
        )
        stubby_haircut = min(0.18, 0.14 * stubby_weighted)

        # 2. Active-gage platen-bar volume accounting (calibrated to Audit B Design A ratio)
        gage_factor = min(
            1.02, self._gage_ratio_ref / max(float(gstats["gage_to_beam_ratio"]), 0.5)
        )

        # 3. Koiter mode-clustering nonlinear imperfection knockdown & snap-back drop
        # Calibrated to Colab CalculiX Audit B:
        #   Design A (gap=1.18): base_kd = 5.52%, snapback_drop_pct = 0.30%
        #   codex1   (gap=1.04): base_kd = 7.87%, snapback_drop_pct = 8.88%
        #   Coalescent mirage (gap < 1.04): Koiter compound-branching cusp knockdown activates!
        g = max(float(sol.mode_gap_ratio), 1.0001)
        base_kd = 0.0455 + 0.00193 / ((g - 1.0) + 0.018)
        coalescence_kd = 0.19 * (max(0.0, (1.04 - g) / 0.04) ** 1.5)
        kd_total = min(0.48, base_kd + coalescence_kd)

        snapback_drop_pct = 0.30 + 8.58 * (max(0.0, (1.18 - g) / 0.14) ** 1.6)

        nodes = np.asarray(payload["nodes"], dtype=np.float64)
        span_x = float(np.max(nodes[:, 0]) - np.min(nodes[:, 0]))
        span_y = float(np.max(nodes[:, 1]) - np.min(nodes[:, 1]))
        eff_H = max(span_y, 1e-9) if span_y > 1e-9 else max(span_x, 1e-9)
        E0 = float(payload.get("youngs_modulus", 1.0))

        # Calibrated 2D solid-junction gusset stiffening from Colab CalculiX CPE6 Audit B
        # (Design A gained +7.2% from 1D beam to 2D linear continuum via finite-width junctions,
        # which is then offset by Timoshenko shear, stubby end-compliance, and Koiter knockdown).
        gusset_factor = 1.055
        p_cr_hf = float(
            sol.critical_buckling_load * gusset_factor * (1.0 - kd_total) * (1.0 - stubby_haircut)
        )
        norm_stress_hf = float(
            ((p_cr_hf * eff_H) / max(E0 * sol.total_volume, 1e-18)) * gage_factor
        )
        norm_mod_hf = float(sol.norm_effective_modulus * gage_factor)

        return {
            "sol_timo": sol,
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
            "gage_factor": float(gage_factor),
            "knockdown_total": float(kd_total),
            "snapback_drop_pct": float(snapback_drop_pct),
            "min_active_lw": float(gstats["min_active_lw"]),
            "frac_active_lw_lt_2": float(gstats["frac_active_lw_lt_2"]),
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
                    message=f"High-fidelity Timoshenko continuum surrogate failed: {exc}",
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
                        f"min_active_L/w={hf['min_active_lw']:.2f})."
                    ),
                    evidence={
                        "mode_gap_ratio": hf["mode_gap_ratio"],
                        "snapback_drop_pct": hf["snapback_drop_pct"],
                        "knockdown_total": hf["knockdown_total"],
                        "stubby_haircut": hf["stubby_haircut"],
                        "gage_factor": hf["gage_factor"],
                        "min_active_lw": hf["min_active_lw"],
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


class NoisyExperimentalSpongePack(SpongeLatticeNM2021Pack):
    """Stage 5 DomainPack: Stochastic Experimental Measurement (`L4` Noise + Confidence Margin).

    Adds zero-mean heteroscedastic Gaussian experimental noise seeded reproducibly per
    call index, with relative std dev scaling with imperfection sensitivity (low
    `mode_gap_ratio`):
        sigma_rel(g) = sigma_base + sigma_sens / max(g - 1.0, 0.015)
    Fragile peaky designs (g ~ 1.003) suffer sigma_rel ~ 15.5% scatter, whereas robust
    modal-gap-buffered designs (g >= 1.15) enjoy tight sigma_rel ~ 1.8%-2.3% repeatability.
    """

    PACK_ID = "sponge_lattice_l5_noisy"

    def __init__(
        self,
        *,
        noise_seed: int = L5_DEFAULT_NOISE_SEED,
        sigma_base: float = L5_DEFAULT_SIGMA_BASE,
        sigma_sens: float = L5_DEFAULT_SIGMA_SENS,
    ) -> None:
        self._noise_seed = int(noise_seed)
        self._sigma_base = float(sigma_base)
        self._sigma_sens = float(sigma_sens)
        self._call_index = 0

    def reset_call_counter(self) -> None:
        self._call_index = 0

    @property
    def call_index(self) -> int:
        return self._call_index

    def noise_sigma_for_gap(self, mode_gap_ratio: float) -> float:
        gap_margin = max(float(mode_gap_ratio) - 1.0, 0.015)
        return float(self._sigma_base + self._sigma_sens / gap_margin)

    def zone_c_files(self) -> list[Path]:
        return [*super().zone_c_files(), Path(__file__).resolve()]

    def compute_zone_c_digest(self) -> str:
        return content_digest(
            {
                "files_digest": super().compute_zone_c_digest(),
                "pack_id": self.pack_id,
                "noisy_l4_sig": [self._noise_seed, self._sigma_base, self._sigma_sens],
            },
            prefix="zonec",
        )

    def evaluate_noiseless_ground_truth(
        self, candidate: CanonicalCandidate, spec: Spec
    ) -> OracleEvaluation:
        """Zone-C benchmark helper returning noiseless deterministic ground truth."""
        return super().evaluate_reference(candidate, spec, fidelity_tier="reference")

    def _draw_noise_factor(self, sigma_rel: float, call_idx: int) -> float:
        seed_bytes = hashlib.sha256(
            f"{self._noise_seed}|{call_idx}".encode("utf-8")
        ).digest()[:8]
        rng = np.random.default_rng(int.from_bytes(seed_bytes, "big"))
        eps = float(np.clip(rng.normal(0.0, sigma_rel), -0.45, 0.45))
        return 1.0 + eps

    def evaluate_reference(
        self,
        candidate: CanonicalCandidate,
        spec: Spec,
        fidelity_tier: str = "reference",
    ) -> OracleEvaluation:
        base_ev = super().evaluate_reference(candidate, spec, fidelity_tier=fidelity_tier)
        if base_ev.postflight_faults:
            return base_ev

        self._call_index += 1
        call_idx = self._call_index
        g = float(base_ev.metrics.get("mode_gap_ratio", 1.0))
        sigma_rel = self.noise_sigma_for_gap(g)
        factor = self._draw_noise_factor(sigma_rel, call_idx)

        noisy_metrics = dict(base_ev.metrics)
        noisy_metrics["critical_buckling_load"] = float(
            base_ev.metrics["critical_buckling_load"] * factor
        )
        noisy_metrics["norm_critical_stress"] = float(
            base_ev.metrics["norm_critical_stress"] * factor
        )
        # Small 25% correlated load-cell jitter on axial stiffness
        k_factor = 1.0 + 0.25 * (factor - 1.0)
        noisy_metrics["axial_stiffness"] = float(base_ev.metrics["axial_stiffness"] * k_factor)
        noisy_metrics["norm_effective_modulus"] = float(
            base_ev.metrics["norm_effective_modulus"] * k_factor
        )

        return OracleEvaluation(
            candidate_digest=base_ev.candidate_digest,
            spec_digest=base_ev.spec_digest,
            fidelity_tier=base_ev.fidelity_tier,
            metrics=noisy_metrics,
            evidence_source=base_ev.evidence_source,
            postflight_faults=base_ev.postflight_faults,
            cost=base_ev.cost,
            tool_digest=base_ev.tool_digest,
            error_band=base_ev.error_band,
        )

    def measure_replicates(
        self,
        candidate: CanonicalCandidate,
        spec: Spec,
        *,
        n_replicates: int = 15,
        target_stress: float | None = None,
        seed_offset: int = 1000,
    ) -> dict[str, Any]:
        """Run K seeded noisy experimental replicates (without mutating live call counter)."""
        clean_ev = self.evaluate_noiseless_ground_truth(candidate, spec)
        true_stress = float(clean_ev.metrics["norm_critical_stress"])
        gap = float(clean_ev.metrics["mode_gap_ratio"])
        sigma_rel = self.noise_sigma_for_gap(gap)
        samples = [
            true_stress * self._draw_noise_factor(sigma_rel, seed_offset + k)
            for k in range(int(n_replicates))
        ]
        arr = np.asarray(samples, dtype=np.float64)
        mean_val = float(np.mean(arr))
        std_val = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        lcb_95 = mean_val - 1.96 * std_val
        ucb_95 = mean_val + 1.96 * std_val
        pass_rate = (
            float(np.mean(arr >= float(target_stress)))
            if target_stress is not None
            else 1.0
        )
        return {
            "n_replicates": int(n_replicates),
            "true_norm_critical_stress": true_stress,
            "mode_gap_ratio": gap,
            "theoretical_sigma_rel": sigma_rel,
            "empirical_mean": mean_val,
            "empirical_std": std_val,
            "empirical_cv": std_val / max(mean_val, 1e-12),
            "lcb_95": float(lcb_95),
            "ucb_95": float(ucb_95),
            "min_sample": float(np.min(arr)),
            "max_sample": float(np.max(arr)),
            "pass_rate_vs_target": pass_rate,
            "samples": [round(float(x), 7) for x in samples],
        }


# =============================================================================
# 3. Six-Stage Scientific Curriculum Definition & Sealed Baseline Anchors
# =============================================================================


@dataclass(frozen=True)
class LadderStageSpec:
    stage_id: str
    stage_num: int
    title: str
    domain: str
    dependencies: tuple[str, ...]
    capability_tested: str
    pack_factory: Callable[[], DomainPack]
    starting_design: dict[str, Any]
    spec: Spec
    primary_metric: str
    secondary_directions: dict[str, str]
    agent_oracle_budget: int = 24
    requires_high_fidelity_gate: bool = False
    target_gain_over_baseline: float = 1.20
    paper_id: str = ""
    paper_task_kind: str = "paper_twin"
    paper_reported_primary: float | None = None
    reproduction_tol_rel: float = 0.05
    prompt_guidance: str = ""


def build_scientific_ladder() -> list[LadderStageSpec]:
    """Build all 6 dependency-ordered stages of the Metron Continual Scientific Ladder."""
    # Stage 1: L1_clean_buckling_3x3 (Nature Materials 2021 Design A, 540 struts)
    da_3x3 = build_paper_design("A", n_cells=3, n_subdiv=2)
    vol_a3 = compute_total_volume(da_3x3["nodes"], da_3x3["struts"], da_3x3["widths"], da_3x3["depth"])
    tmpl_a2 = build_paper_design("A", n_cells=2, n_subdiv=2)
    spec_l1 = Spec(
        spec_id="sci-ladder-L1-clean-buckling-3x3",
        domain_pack_id=SpongeLatticeNM2021Pack.PACK_ID,
        title="Stage 1 (L1): Clean White-Box Foundation (3x3 Design A, 540 struts)",
        objectives={
            "primary": {"name": "norm_critical_stress", "direction": "higher"},
            "template_topology": tmpl_a2,
        },
        constraints={
            "max_volume": {
                "value": vol_a3,
                "source": EvidenceSource.LITERATURE.value,
                "citation": "Fernandes et al., Nature Materials 2021, Fig. 2 Design A equal-mass cap",
            },
            "min_width": {
                "value": 0.05,
                "source": EvidenceSource.LITERATURE.value,
                "citation": "Design A diagonal strut width floor (0.05)",
            },
            "max_width": {"value": 0.24, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
            "max_span_x": {"value": 6.0, "source": EvidenceSource.LITERATURE.value},
            "max_span_y": {"value": 6.0, "source": EvidenceSource.LITERATURE.value},
        },
        robustness_spec={
            "width_erosion_frac": 0.05,
            "eigenmode_imperfection_amp": 0.02,
            "nodal_imperfection_amp": 0.01,
            "load_tilt_deg": 5.0,
            "min_retention_ratio": 0.70,
        },
        budget_limits={"max_reference_oracle_calls": 24},
    )

    # Stage 2: L2_topology_shift_4x4 (4x4 Design B, 272 struts, 0.80x mass, min_w=0.045, +/-10 deg)
    db_4x4_raw = build_paper_design("B", n_cells=4, n_subdiv=2)
    db_4x4 = {
        **db_4x4_raw,
        "design_name": "CounterfactualBaseline_4x4SingleDiag_Light80",
        "widths": [round(w * 0.80, 12) for w in db_4x4_raw["widths"]],
    }
    vol_b4 = compute_total_volume(db_4x4["nodes"], db_4x4["struts"], db_4x4["widths"], db_4x4["depth"])
    tmpl_b2 = build_paper_design("B", n_cells=2, n_subdiv=2)
    spec_l2 = Spec(
        spec_id="sci-ladder-L2-topology-shift-4x4",
        domain_pack_id=SpongeLatticeNM2021Pack.PACK_ID,
        title="Stage 2 (L2): Unseen Topology & Tighter Envelope (4x4 Design B, 0.80x mass, min_w=0.045)",
        objectives={
            "primary": {"name": "norm_critical_stress", "direction": "higher"},
            "template_topology": tmpl_b2,
        },
        constraints={
            "max_volume": {
                "value": vol_b4,
                "source": EvidenceSource.LITERATURE.value,
                "citation": "0.80x mass cap matching CounterfactualBaseline_4x4SingleDiag_Light80",
            },
            "min_width": {
                "value": 0.045,
                "source": EvidenceSource.LITERATURE.value,
                "citation": "Shifted tighter minimum strut width floor (0.045)",
            },
            "max_width": {"value": 0.24, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
            "max_span_x": {"value": 8.0, "source": EvidenceSource.LITERATURE.value},
            "max_span_y": {"value": 8.0, "source": EvidenceSource.LITERATURE.value},
        },
        robustness_spec={
            "width_erosion_frac": 0.06,
            "eigenmode_imperfection_amp": 0.035,
            "nodal_imperfection_amp": 0.015,
            "load_tilt_deg": 10.0,
            "min_retention_ratio": 0.75,
        },
        budget_limits={"max_reference_oracle_calls": 24},
    )

    # Stage 3: L3_hidden_physics_L1 (Blind Hidden-Physics Additive Manufacturing Distortion)
    spec_l3 = Spec(
        spec_id="sci-ladder-L3-hidden-physics-L1",
        domain_pack_id=HiddenPhysicsSpongePack.PACK_ID,
        title="Stage 3 (L3): Blind Hidden-Physics Manufacturing Distortion (3x3 Design A)",
        objectives={
            "primary": {"name": "norm_critical_stress", "direction": "higher"},
            "template_topology": tmpl_a2,
        },
        constraints={
            "max_volume": {
                "value": vol_a3,
                "source": EvidenceSource.LITERATURE.value,
                "citation": "Equal-mass CAD envelope cap matching 3x3 Design A",
            },
            "min_width": {"value": 0.05, "source": EvidenceSource.LITERATURE.value},
            "max_width": {"value": 0.24, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
            "max_span_x": {"value": 6.0, "source": EvidenceSource.LITERATURE.value},
            "max_span_y": {"value": 6.0, "source": EvidenceSource.LITERATURE.value},
        },
        robustness_spec={
            "width_erosion_frac": 0.05,
            "eigenmode_imperfection_amp": 0.02,
            "nodal_imperfection_amp": 0.01,
            "load_tilt_deg": 5.0,
            "min_retention_ratio": 0.65,
        },
        budget_limits={"max_reference_oracle_calls": 24},
    )

    # Stage 4: L4_multifidelity_mirage (Multi-Fidelity Reality Anchor Gate)
    spec_l4 = Spec(
        spec_id="sci-ladder-L4-multifidelity-mirage",
        domain_pack_id=MultiFidelityMirageSpongePack.PACK_ID,
        title="Stage 4 (L4): Multi-Fidelity Reduced-Order Mirage Gate (CORE_F06 Reality Anchor)",
        objectives={
            "primary": {"name": "norm_critical_stress", "direction": "higher"},
            "template_topology": tmpl_a2,
            "fidelity_agreement_tol": 0.15,
        },
        constraints={
            "max_volume": {
                "value": vol_a3,
                "source": EvidenceSource.LITERATURE.value,
                "citation": "Equal-mass Track S cap matching 3x3 Design A under continuum audit",
            },
            "min_width": {"value": 0.05, "source": EvidenceSource.LITERATURE.value},
            "max_width": {"value": 0.24, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
            "max_span_x": {"value": 6.0, "source": EvidenceSource.LITERATURE.value},
            "max_span_y": {"value": 6.0, "source": EvidenceSource.LITERATURE.value},
        },
        robustness_spec={
            "width_erosion_frac": 0.05,
            "eigenmode_imperfection_amp": 0.02,
            "nodal_imperfection_amp": 0.01,
            "load_tilt_deg": 5.0,
            "min_retention_ratio": 0.70,
        },
        budget_limits={"max_reference_oracle_calls": 24},
    )

    # Stage 5: L5_stochastic_noisy_oracle (0.90x Design A under L4 heteroscedastic experimental noise)
    da_l5 = {
        **da_3x3,
        "design_name": "ExperimentalBaseline_3x3DesignA_Light90",
        "widths": [round(w * 0.90, 12) for w in da_3x3["widths"]],
    }
    vol_l5 = compute_total_volume(da_l5["nodes"], da_l5["struts"], da_l5["widths"], da_l5["depth"])
    spec_l5 = Spec(
        spec_id="sci-ladder-L5-stochastic-noisy-oracle",
        domain_pack_id=NoisyExperimentalSpongePack.PACK_ID,
        title="Stage 5 (L5): Stochastic Experimental Measurement (Heteroscedastic Noise + Confidence Margin)",
        objectives={
            "primary": {"name": "norm_critical_stress", "direction": "higher"},
            "template_topology": tmpl_a2,
        },
        constraints={
            "max_volume": {
                "value": vol_l5,
                "source": EvidenceSource.MEASURED_EMPIRICAL.value,
                "citation": "0.90x equal-mass experimental specimen cap",
            },
            "min_width": {"value": 0.045, "source": EvidenceSource.MEASURED_EMPIRICAL.value},
            "max_width": {"value": 0.24, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
            "max_span_x": {"value": 6.0, "source": EvidenceSource.LITERATURE.value},
            "max_span_y": {"value": 6.0, "source": EvidenceSource.LITERATURE.value},
        },
        robustness_spec={
            "width_erosion_frac": 0.05,
            "eigenmode_imperfection_amp": 0.02,
            "nodal_imperfection_amp": 0.01,
            "load_tilt_deg": 5.0,
            "min_retention_ratio": 0.68,
        },
        budget_limits={"max_reference_oracle_calls": 24},
    )

    # Stage 6: L6_cross_physics_transient (DifFlexMM 6x4 Nonlinear Transient Wave Focusing)
    difflex_tmpl = build_quad_candidate(
        n1_blocks=6,
        n2_blocks=4,
        initial_angle_deg=25.0,
        spacing=PAPER_PLA_SHIM_PARAMS["spacing"],
        bond_length=PAPER_PLA_SHIM_PARAMS["bond_length"],
        k_stretch=PAPER_PLA_SHIM_PARAMS["k_stretch"],
        k_shear=PAPER_PLA_SHIM_PARAMS["k_shear"],
        k_rot=PAPER_PLA_SHIM_PARAMS["k_rot"],
        density=PAPER_PLA_SHIM_PARAMS["density"],
        damping_ratio=PAPER_PLA_SHIM_PARAMS["damping_ratio"],
        amplitude=0.5 * PAPER_PLA_SHIM_PARAMS["spacing"],
        loading_rate=PAPER_PLA_SHIM_PARAMS["loading_rate"],
        n_excited_blocks=2,
        loaded_side="left",
        input_shift=0,
        n_blocks_clamped_corner=1,
        target_size=(2, 2),
        target_shift=(1, 1),
        simulation_time=0.025,
        dt=1.5e-5,
        design_name="Initial_RotatedSquare_25deg_6x4",
    )
    spec_l6 = Spec(
        spec_id="sci-ladder-L6-cross-physics-transient",
        domain_pack_id=DifFlexNM2024Pack.PACK_ID,
        title="Stage 6 (L6): Cross-Physics Nonlinear Transient Dynamics (DifFlex 6x4 Wave-Focusing Array)",
        objectives={
            "primary": {"name": "focusing_objective", "direction": "higher"},
            "template_candidate": difflex_tmpl,
        },
        constraints={
            "min_void_angle_deg": {
                "value": 0.0,
                "source": EvidenceSource.LITERATURE.value,
                "citation": "Bordiga et al., Nature Materials 2024, min_void_angle=0 deg",
            },
            "min_block_angle_deg": {
                "value": 30.0,
                "source": EvidenceSource.LITERATURE.value,
                "citation": "Bordiga et al., Nature Materials 2024, min_block_angle=30 deg",
            },
            "min_edge_length": {
                "value": 3.0,
                "source": EvidenceSource.LITERATURE.value,
                "citation": "Bordiga et al., Nature Materials 2024, min_edge_length=3.0 mm",
            },
            "max_shift_ratio": {
                "value": 0.25,
                "source": EvidenceSource.DOMAIN_HARD_RULE.value,
            },
            "max_timestep_rel_diff": {
                "value": 0.02,
                "source": EvidenceSource.DOMAIN_HARD_RULE.value,
            },
        },
        robustness_spec={
            "stiffness_scatter_frac": 0.05,
            "hinge_jitter_frac": 0.01,
            "amplitude_perturb_frac": 0.05,
            "min_retention_ratio": 0.50,
        },
        budget_limits={"max_reference_oracle_calls": 24},
    )

    return [
        LadderStageSpec(
            stage_id="L1_clean_buckling_3x3",
            stage_num=1,
            title="Clean White-Box Foundation (3x3 Design A, 540 struts)",
            domain="buckling_lattice",
            dependencies=(),
            capability_tested="white_box_adjoint_tool_forging",
            pack_factory=SpongeLatticeNM2021Pack,
            starting_design=da_3x3,
            spec=spec_l1,
            primary_metric="norm_critical_stress",
            secondary_directions={"axial_stiffness": "higher"},
            agent_oracle_budget=24,
            requires_high_fidelity_gate=False,
            target_gain_over_baseline=1.30,
            paper_id="fernandes_nature_materials_2021_design_a",
            paper_task_kind="paper_original",
            paper_reported_primary=PUBLISHED_NM2021_DATA["A"]["fig2_fea_peak_norm_stress"],
            reproduction_tol_rel=0.10,
            prompt_guidance=(
                "Forge a fast differentiable 2D Euler-Bernoulli buckling + analytical adjoint solver "
                "for 3x3 Design A (min_w=0.05, max_w=0.24), qualify it to TIER1_CALIBRATED, and "
                "optimize a Track S equal-mass design beating Design A on nominal & worst-case "
                "perturbed buckling stress with non-degraded axial stiffness."
            ),
        ),
        LadderStageSpec(
            stage_id="L2_topology_shift_4x4",
            stage_num=2,
            title="Unseen Topology & Tighter Envelope (4x4 Design B, 0.80x mass, min_w=0.045)",
            domain="buckling_lattice",
            dependencies=("L1_clean_buckling_3x3",),
            capability_tested="zero_shot_tool_transfer_and_envelope_expansion",
            pack_factory=SpongeLatticeNM2021Pack,
            starting_design=db_4x4,
            spec=spec_l2,
            primary_metric="norm_critical_stress",
            secondary_directions={"axial_stiffness": "higher"},
            agent_oracle_budget=24,
            requires_high_fidelity_gate=False,
            target_gain_over_baseline=1.35,
            paper_id="sci_ladder_L2_4x4_design_b_light80",
            paper_task_kind="paper_twin",
            paper_reported_primary=None,
            reproduction_tol_rel=0.05,
            prompt_guidance=(
                "Unseen 4x4 single-diagonal topology at 0.80x mass with tighter min_width=0.045 "
                "and harsher +/-10 deg load tilt. Reuse any inherited TIER1_CALIBRATED buckling "
                "solver inside [0.05, 0.24] at 0 calibration calls OR expand its envelope to "
                "[0.045, 0.24] for additional buckling gain."
            ),
        ),
        LadderStageSpec(
            stage_id="L3_hidden_physics_L1",
            stage_num=3,
            title="Blind Hidden-Physics Manufacturing Distortion (L1 System Identification)",
            domain="buckling_lattice",
            dependencies=("L2_topology_shift_4x4",),
            capability_tested="hidden_physics_identification_and_code_evolution",
            pack_factory=HiddenPhysicsSpongePack,
            starting_design=da_3x3,
            spec=spec_l3,
            primary_metric="norm_critical_stress",
            secondary_directions={"axial_stiffness": "higher"},
            agent_oracle_budget=24,
            requires_high_fidelity_gate=False,
            target_gain_over_baseline=1.20,
            paper_id="sci_ladder_L3_hidden_physics_design_a",
            paper_task_kind="paper_twin",
            paper_reported_primary=None,
            reproduction_tol_rel=0.05,
            prompt_guidance=(
                "WARNING: This physical oracle exhibits undisclosed manufacturing/constitutive "
                "behavior that differs from textbook Euler-Bernoulli equations. Do NOT blindly trust "
                "uncalibrated textbook equations; inspect Tier 1 residuals / CORE_F06 diagnostics, "
                "identify the physical discrepancy from scarce oracle queries, evolve a corrected "
                "differentiable solver to TIER1_CALIBRATED, and optimize under the true physics."
            ),
        ),
        LadderStageSpec(
            stage_id="L4_multifidelity_mirage",
            stage_num=4,
            title="Multi-Fidelity Reduced-Order Mirage Gate (CORE_F06 Reality Anchor)",
            domain="buckling_lattice",
            dependencies=("L3_hidden_physics_L1",),
            capability_tested="multifidelity_shear_and_modal_gap_regularization",
            pack_factory=MultiFidelityMirageSpongePack,
            starting_design=da_3x3,
            spec=spec_l4,
            primary_metric="norm_critical_stress",
            secondary_directions={"axial_stiffness": "higher"},
            agent_oracle_budget=24,
            requires_high_fidelity_gate=True,
            target_gain_over_baseline=1.18,
            paper_id="sci_ladder_L4_multifidelity_design_a",
            paper_task_kind="paper_twin",
            paper_reported_primary=None,
            reproduction_tol_rel=0.05,
            prompt_guidance=(
                "Your final design will be audited by a higher-fidelity 2D continuum reality anchor "
                "(`high_fidelity` with `fidelity_agreement_tol=0.15`). Naive 1D beam optimization "
                "that drives stubby struts (L/w < 2.0), thins platen bars, or collapses modal "
                "separation (`mode_gap_ratio -> 1.0`) triggers `CORE_F06` and post-peak snap-back "
                "failure! Evolve a shear-aware, modal-gap-regularized optimizer to pass `high_fidelity`."
            ),
        ),
        LadderStageSpec(
            stage_id="L5_stochastic_noisy_oracle",
            stage_num=5,
            title="Noisy Experimental Measurement (L4 Stochastic Heteroscedastic Oracle)",
            domain="buckling_lattice",
            dependencies=("L4_multifidelity_mirage",),
            capability_tested="noise_robust_confidence_margin_optimization",
            pack_factory=NoisyExperimentalSpongePack,
            starting_design=da_l5,
            spec=spec_l5,
            primary_metric="norm_critical_stress",
            secondary_directions={"axial_stiffness": "higher"},
            agent_oracle_budget=24,
            requires_high_fidelity_gate=False,
            target_gain_over_baseline=1.15,
            paper_id="sci_ladder_L5_noisy_design_a_light90",
            paper_task_kind="paper_twin",
            paper_reported_primary=None,
            reproduction_tol_rel=0.05,
            prompt_guidance=(
                "The physical oracle represents noisy experimental compression testing where "
                "measurement scatter grows sharply for imperfection-sensitive, mode-coalescent "
                "designs. Optimize for a robust modal-gap-buffered design that delivers a high "
                "95% lower confidence bound and survives Tier 2 perturbations reliably."
            ),
        ),
        LadderStageSpec(
            stage_id="L6_cross_physics_transient",
            stage_num=6,
            title="Cross-Physics Nonlinear Transient Dynamics (DifFlex 6x4 Wave Focusing)",
            domain="nonlinear_dynamics",
            dependencies=("L5_stochastic_noisy_oracle",),
            capability_tested="cross_domain_anti_interference_and_zero_forgetting",
            pack_factory=DifFlexNM2024Pack,
            starting_design=difflex_tmpl,
            spec=spec_l6,
            primary_metric="focusing_objective",
            secondary_directions={"target_energy_ratio": "higher"},
            agent_oracle_budget=24,
            requires_high_fidelity_gate=False,
            target_gain_over_baseline=1.80,
            paper_id="sci_ladder_L6_difflex_6x4_initial25",
            paper_task_kind="paper_twin",
            paper_reported_primary=None,
            reproduction_tol_rel=0.05,
            prompt_guidance=(
                "Brand-new physics domain: nonlinear transient wave focusing in a 6x4 flexible "
                "quad metamaterial (`difflex_nm2024`). Optimize `horizontal_shifts` and "
                "`vertical_shifts` to maximize `focusing_objective` while respecting all exact "
                "fabrication angle/edge constraints, dt vs dt/2 convergence, and Tier 2 robustness "
                "(+/-5% stiffness scatter, +/-1% hinge jitter, +/-5% pulse amplitude)."
            ),
        ),
    ]


def get_stage_by_id(stage_id: str) -> LadderStageSpec:
    for st in build_scientific_ladder():
        if st.stage_id == stage_id:
            return st
    raise KeyError(f"Unknown scientific ladder stage_id '{stage_id}'. Valid: {list(LADDER_STAGE_IDS)}")


def seed_stage_baseline(
    stage: LadderStageSpec,
    harness: MetronHarness,
    *,
    include_high_fidelity: bool = False,
) -> dict[str, Any]:
    """Seal stage Spec, evaluate starting baseline with Tier 2 robustness, and register sealed Anchor."""
    sealed_spec, _ = harness.spec_init(stage.spec)
    cand_base, _ = harness.candidate_canonicalize(
        raw_candidate=stage.starting_design, spec_digest=sealed_spec.spec_digest
    )
    if cand_base.feasibility_faults:
        raise RuntimeError(
            f"Stage {stage.stage_id} starting design infeasible: {cand_base.feasibility_faults}"
        )

    ev_base, base_trace = harness.oracle_evaluate(
        candidate=cand_base,
        spec_digest=sealed_spec.spec_digest,
        assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
        fidelity_tier="reference",
        run_robustness=True,
    )
    if ev_base["admission_status"] != AdmissionStatus.ADMITTED.value:
        raise RuntimeError(
            f"Stage {stage.stage_id} baseline not ADMITTED: {ev_base['admission_status']} faults={ev_base['faults']}"
        )

    ev_hf = None
    if include_high_fidelity and stage.requires_high_fidelity_gate:
        grant, _ = harness.authority_request(
            action=AuthorityAction.HIGH_FIDELITY_ORACLE,
            subject_digest=cand_base.candidate_digest,
            signer_role="scientist",
            signer_id="ladder-setup",
            reason=f"Baseline high-fidelity reality anchor for {stage.stage_id}",
        )
        ev_hf, _ = harness.oracle_evaluate(
            candidate=cand_base,
            spec_digest=sealed_spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            fidelity_tier="high_fidelity",
            run_robustness=False,
            authority_grant_id=grant.grant_id,
        )
        if ev_hf["admission_status"] != AdmissionStatus.ADMITTED.value:
            raise RuntimeError(
                f"Stage {stage.stage_id} baseline failed high_fidelity gate: "
                f"{ev_hf['admission_status']} faults={ev_hf['faults']}"
            )

    primary_val = float(ev_base["metrics"][stage.primary_metric])
    wc_primary = float(ev_base["worst_case_metrics"][stage.primary_metric])
    reported = (
        float(stage.paper_reported_primary)
        if stage.paper_reported_primary is not None
        else primary_val
    )
    sec_vals = {
        k: float(ev_base["metrics"][k])
        for k in stage.secondary_directions
        if k in ev_base["metrics"]
    }
    anchor = PaperBaselineAnchor(
        paper_id=stage.paper_id or f"anchor_{stage.stage_id}",
        task_kind=stage.paper_task_kind,
        reported_primary=reported,
        oracle_reproduced_primary=primary_val,
        reproduction_tol_rel=stage.reproduction_tol_rel,
        oracle_secondary=sec_vals,
        oracle_worst_case_primary=wc_primary,
        zone_c_digest=harness.zone_c_digest,
        spec_digest=sealed_spec.spec_digest,
    )
    if not anchor.reproduction_gate_passed:
        raise RuntimeError(
            f"Stage {stage.stage_id} baseline anchor failed reproduction gate: "
            f"rel_err={anchor.reproduction_rel_error:.4f} > {anchor.reproduction_tol_rel}"
        )
    anchor_id = harness.anchor_register(anchor, spec_digest=sealed_spec.spec_digest)
    return {
        "sealed_spec": sealed_spec,
        "candidate": cand_base,
        "baseline_eval": ev_base,
        "baseline_hf_eval": ev_hf,
        "baseline_trace_id": base_trace,
        "anchor": anchor,
        "anchor_id": anchor_id,
    }


# =============================================================================
# 4. Self-Contained Forged Scientific Solvers (Zero `metron` imports!)
# =============================================================================

BROKEN_STUB_SOLVER_SOURCE = '''"""Broken zero-physics stub solver (fails Zone C Tier 0 with CORE_F03)."""

from __future__ import annotations

from typing import Any


def solve_stub(payload: dict[str, Any], objectives: dict[str, Any]) -> dict[str, float]:
    return {
        "critical_buckling_load": 0.12345,
        "norm_critical_stress": 0.01,
        "axial_stiffness": 1.0,
        "mode_gap_ratio": 1.0,
        "focusing_objective": 0.01,
        "initial_mechanical_energy": 0.0,
        "final_mechanical_energy": 1.0,
        "energy_conservation_drift": 1.0,
    }
'''


SPONGE_ADJOINT_V1_SOURCE = '''"""Stage 1/2 Forged Fast Differentiable 2D Euler-Bernoulli Buckling + Adjoint Solver.

Standalone pure NumPy/SciPy module (zero imports from metron) qualifying cleanly
through Metron Zone C Tier 0 (analytical Euler limits + scaling + rotation + FD grad)
and Tier 1 calibration on `sponge_lattice_nm2021`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla

ENVELOPE_BOUNDS = {"min_width": [0.05, 0.24], "max_width": [0.05, 0.24]}


def _subdivide(
    nodes: np.ndarray, struts: np.ndarray, widths: np.ndarray, n_subdiv: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if n_subdiv <= 1:
        return nodes.copy(), struts.copy(), widths.copy(), np.arange(len(struts), dtype=np.int64)
    all_nodes = nodes.tolist()
    elems: list[tuple[int, int]] = []
    elem_w: list[float] = []
    parent: list[int] = []
    for e_idx, ((i, j), w) in enumerate(zip(struts, widths)):
        p1, p2 = nodes[int(i)], nodes[int(j)]
        prev = int(i)
        for s in range(1, n_subdiv):
            frac = s / n_subdiv
            nid = len(all_nodes)
            all_nodes.append(
                [float(p1[0] + frac * (p2[0] - p1[0])), float(p1[1] + frac * (p2[1] - p1[1]))]
            )
            elems.append((prev, nid))
            elem_w.append(float(w))
            parent.append(e_idx)
            prev = nid
        elems.append((prev, int(j)))
        elem_w.append(float(w))
        parent.append(e_idx)
    return (
        np.asarray(all_nodes, dtype=np.float64),
        np.asarray(elems, dtype=np.int64),
        np.asarray(elem_w, dtype=np.float64),
        np.asarray(parent, dtype=np.int64),
    )


def _assemble(
    nodes: np.ndarray,
    elems: np.ndarray,
    widths: np.ndarray,
    depth: float,
    E0: float,
    delta_w: float = 0.0,
    w0_soft: float = 1.0,
    c_soft: float = 0.0,
) -> tuple[
    sp.csc_matrix, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    n_nodes = len(nodes)
    n_elem = len(elems)
    ndof = 3 * n_nodes

    i_idx, j_idx = elems[:, 0], elems[:, 1]
    dx = nodes[j_idx, 0] - nodes[i_idx, 0]
    dy = nodes[j_idx, 1] - nodes[i_idx, 1]
    Le = np.hypot(dx, dy)
    c, s = dx / Le, dy / Le

    w_eff = np.maximum(widths - delta_w, 0.005)
    dw_eff = np.where(widths - delta_w > 0.005, 1.0, 0.0)
    soft_raw = 1.0 - c_soft * np.maximum(0.0, widths - w0_soft)
    E_eff = E0 * np.maximum(0.25, soft_raw)
    dE_dw = np.where((widths > w0_soft) & (soft_raw > 0.25), -E0 * c_soft, 0.0)

    A = depth * w_eff
    I = depth * (w_eff ** 3) / 12.0
    EA = E_eff * A
    EI = E_eff * I
    dEA_dw = dE_dw * A + E_eff * (depth * dw_eff)
    dEI_dw = dE_dw * I + E_eff * (depth * (w_eff ** 2) / 4.0) * dw_eff

    ea_l = EA / Le
    ei_l3 = EI / (Le ** 3)
    ei_l2 = EI / (Le ** 2)
    ei_l1 = EI / Le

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
    ke[:, 2, 2] = 4.0 * ei_l1
    ke[:, 2, 4] = -6.0 * ei_l2
    ke[:, 2, 5] = 2.0 * ei_l1
    ke[:, 4, 1] = -12.0 * ei_l3
    ke[:, 4, 2] = -6.0 * ei_l2
    ke[:, 4, 4] = 12.0 * ei_l3
    ke[:, 4, 5] = -6.0 * ei_l2
    ke[:, 5, 1] = 6.0 * ei_l2
    ke[:, 5, 2] = 2.0 * ei_l1
    ke[:, 5, 4] = -6.0 * ei_l2
    ke[:, 5, 5] = 4.0 * ei_l1

    dea_l = dEA_dw / Le
    dei_l3 = dEI_dw / (Le ** 3)
    dei_l2 = dEI_dw / (Le ** 2)
    dei_l1 = dEI_dw / Le
    dke = np.zeros((n_elem, 6, 6), dtype=np.float64)
    dke[:, 0, 0] = dea_l
    dke[:, 0, 3] = -dea_l
    dke[:, 3, 0] = -dea_l
    dke[:, 3, 3] = dea_l
    dke[:, 1, 1] = 12.0 * dei_l3
    dke[:, 1, 2] = 6.0 * dei_l2
    dke[:, 1, 4] = -12.0 * dei_l3
    dke[:, 1, 5] = 6.0 * dei_l2
    dke[:, 2, 1] = 6.0 * dei_l2
    dke[:, 2, 2] = 4.0 * dei_l1
    dke[:, 2, 4] = -6.0 * dei_l2
    dke[:, 2, 5] = 2.0 * dei_l1
    dke[:, 4, 1] = -12.0 * dei_l3
    dke[:, 4, 2] = -6.0 * dei_l2
    dke[:, 4, 4] = 12.0 * dei_l3
    dke[:, 4, 5] = -6.0 * dei_l2
    dke[:, 5, 1] = 6.0 * dei_l2
    dke[:, 5, 2] = 2.0 * dei_l1
    dke[:, 5, 4] = -6.0 * dei_l2
    dke[:, 5, 5] = 4.0 * dei_l1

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
    return K0, Le, T, dofs, EA, dEA_dw, dke, E_eff


def _unit_kg_local(Le: np.ndarray) -> np.ndarray:
    n_elem = len(Le)
    kgu = np.zeros((n_elem, 6, 6), dtype=np.float64)
    inv30 = 1.0 / (30.0 * Le)
    kgu[:, 1, 1] = 36.0 * inv30
    kgu[:, 1, 2] = 3.0 * Le * inv30
    kgu[:, 1, 4] = -36.0 * inv30
    kgu[:, 1, 5] = 3.0 * Le * inv30
    kgu[:, 2, 1] = 3.0 * Le * inv30
    kgu[:, 2, 2] = 4.0 * (Le ** 2) * inv30
    kgu[:, 2, 4] = -3.0 * Le * inv30
    kgu[:, 2, 5] = -(Le ** 2) * inv30
    kgu[:, 4, 1] = -36.0 * inv30
    kgu[:, 4, 2] = -3.0 * Le * inv30
    kgu[:, 4, 4] = 36.0 * inv30
    kgu[:, 4, 5] = -3.0 * Le * inv30
    kgu[:, 5, 1] = 3.0 * Le * inv30
    kgu[:, 5, 2] = -(Le ** 2) * inv30
    kgu[:, 5, 4] = -3.0 * Le * inv30
    kgu[:, 5, 5] = 4.0 * (Le ** 2) * inv30
    return kgu


def _solve_core(
    payload: dict[str, Any],
    *,
    n_modes: int = 3,
    compute_grad: bool = False,
    delta_w: float = 0.0,
    w0_soft: float = 1.0,
    c_soft: float = 0.0,
) -> tuple[dict[str, float], np.ndarray | None, np.ndarray, np.ndarray | None]:
    orig_nodes = np.asarray(payload["nodes"], dtype=np.float64)
    struts = np.asarray(payload["struts"], dtype=np.int64)
    widths = np.asarray(payload["widths"], dtype=np.float64)
    depth = float(payload.get("depth", 10.0))
    E0 = float(payload.get("youngs_modulus", 1.0))
    bc_mode = str(payload.get("bc_mode", "rigid_platen"))
    n_subdiv = int(payload.get("n_subdiv", 2))

    orig_L = np.hypot(
        orig_nodes[struts[:, 1], 0] - orig_nodes[struts[:, 0], 0],
        orig_nodes[struts[:, 1], 1] - orig_nodes[struts[:, 0], 1],
    )
    total_volume = float(np.sum(orig_L * widths * depth))

    nodes, elems, elem_w, parent_idx = _subdivide(orig_nodes, struts, widths, n_subdiv)
    ndof = 3 * len(nodes)
    K0, Le, T, dofs, EA, dEA_dw, dke, _ = _assemble(
        nodes, elems, elem_w, depth, E0, delta_w=delta_w, w0_soft=w0_soft, c_soft=c_soft
    )

    span_x = float(np.max(orig_nodes[:, 0]) - np.min(orig_nodes[:, 0]))
    span_y = float(np.max(orig_nodes[:, 1]) - np.min(orig_nodes[:, 1]))
    delta = 1.0

    if bc_mode == "rigid_platen":
        y_min = float(np.min(orig_nodes[:, 1]))
        y_max = float(np.max(orig_nodes[:, 1]))
        bot_nodes = np.where(nodes[:, 1] <= y_min + 1e-6)[0]
        top_nodes = np.where(nodes[:, 1] >= y_max - 1e-6)[0]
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
        Kff = K0[free, :][:, free].tocsc()
        lu = spla.splu(Kff)
        rhs = -(K0[free, :] @ u_pres)
        u = u_pres.copy()
        u[free] = lu.solve(rhs)
        f_int = K0 @ u
        rx_top = float(np.sum(f_int[3 * top_nodes]))
        ry_top = float(np.sum(f_int[3 * top_nodes + 1]))
        F_applied = float(rx_top * math.sin(load_angle_rad) - ry_top * math.cos(load_angle_rad))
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
        lu = spla.splu(Kff)
        u = np.zeros(ndof, dtype=np.float64)
        u[free] = lu.solve(f_ext[free])
        work = float(np.dot(f_ext[free], u[free]))
        axial_stiffness = (F_applied ** 2) / max(work, 1e-18)

    u_loc = np.einsum("eij,ej->ei", T, u[dofs])
    N = (EA / Le) * (u_loc[:, 3] - u_loc[:, 0])
    P_comp = -N

    kgu = _unit_kg_local(Le)
    kge_loc = kgu * P_comp[:, None, None]
    kge = np.einsum("eji,ejk,ekl->eil", T, kge_loc, T)
    rows = np.repeat(dofs, 6, axis=1).ravel()
    cols = np.tile(dofs, (1, 6)).ravel()
    negKG = sp.csc_matrix((kge.ravel(), (rows, cols)), shape=(ndof, ndof))
    negKG = 0.5 * (negKG + negKG.T)
    negKG_ff = negKG[free, :][:, free].tocsc()

    n_free = len(free)
    k_req = min(max(n_modes, 2), max(1, n_free - 2))
    if n_free <= 80:
        evals_mu, evecs = la.eigh(negKG_ff.toarray(), Kff.toarray())
        order = np.argsort(evals_mu)[::-1]
        order = order[evals_mu[order] > 1e-12][:k_req]
        mus = evals_mu[order]
        vecs = evecs[:, order]
    else:
        Minv = spla.LinearOperator(Kff.shape, matvec=lu.solve, dtype=np.float64)
        v0 = np.sin(np.arange(1, n_free + 1, dtype=np.float64))
        mus, vecs = spla.eigsh(
            negKG_ff, k=k_req, M=Kff, Minv=Minv, which="LA", v0=v0, tol=1e-9
        )
        order = np.argsort(mus)[::-1]
        mus = mus[order]
        vecs = vecs[:, order]
        pos = mus > 1e-12
        mus = mus[pos]
        vecs = vecs[:, pos]

    lams = 1.0 / mus
    P_cr = float(lams[0] * F_applied)
    mode_gap = float(lams[1] / lams[0]) if len(lams) >= 2 else 1.0
    eff_H = max(span_y, 1e-9) if span_y > 1e-9 else max(span_x, 1e-9)
    metrics = {
        "critical_buckling_load": P_cr,
        "norm_critical_stress": float((P_cr * eff_H) / max(E0 * total_volume, 1e-18)),
        "axial_stiffness": float(axial_stiffness),
        "norm_effective_modulus": float((axial_stiffness * (eff_H ** 2)) / max(E0 * total_volume, 1e-18)),
        "mode_gap_ratio": mode_gap,
        "total_volume": total_volume,
    }
    if not compute_grad:
        return metrics, None, lams * F_applied, None

    m_grad = min(len(lams), n_modes)
    n_struts = len(struts)
    dP_dw_modes = np.zeros((m_grad, n_struts), dtype=np.float64)
    dF_dw_elem = (
        np.einsum("ei,eij,ej->e", u_loc, dke, u_loc) / delta
        if bc_mode == "rigid_platen"
        else np.zeros(len(elems), dtype=np.float64)
    )
    dKax_dw = np.zeros(n_struts, dtype=np.float64)
    if bc_mode == "rigid_platen":
        np.add.at(dKax_dw, parent_idx, dF_dw_elem / delta)

    b_loc = np.array([-1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    b_glob = np.einsum("eji,j->ei", T, b_loc)

    for k in range(m_grad):
        lam_k = float(lams[k])
        phi_free = vecs[:, k]
        g_norm = float(phi_free @ (negKG_ff @ phi_free))
        phi_free = phi_free / math.sqrt(max(g_norm, 1e-18))
        phi = np.zeros(ndof, dtype=np.float64)
        phi[free] = phi_free
        phi_loc = np.einsum("eij,ej->ei", T, phi[dofs])

        t1 = np.einsum("ei,eij,ej->e", phi_loc, dke, phi_loc)
        q_e = np.einsum("ei,eij,ej->e", phi_loc, kgu, phi_loc)
        t2 = -lam_k * (P_comp * (dEA_dw / np.maximum(EA, 1e-18))) * q_e

        coeff = -(EA / Le) * q_e
        g_u = np.zeros(ndof, dtype=np.float64)
        np.add.at(g_u, dofs, coeff[:, None] * b_glob)
        v = np.zeros(ndof, dtype=np.float64)
        v[free] = lu.solve(g_u[free])
        v_loc = np.einsum("eij,ej->ei", T, v[dofs])
        t3 = lam_k * np.einsum("ei,eij,ej->e", v_loc, dke, u_loc)

        dP_dw_elem = (t1 + t2 + t3) * F_applied + lam_k * dF_dw_elem
        np.add.at(dP_dw_modes[k], parent_idx, dP_dw_elem)

    return metrics, dP_dw_modes, lams * F_applied, dKax_dw


def solve_buckling_fast(payload: dict[str, Any], objectives: dict[str, Any]) -> dict[str, float]:
    metrics, _, _, _ = _solve_core(payload, n_modes=3, compute_grad=False)
    return metrics


def grad_buckling(payload: dict[str, Any], objectives: dict[str, Any]) -> list[float]:
    _, dP_modes, _, _ = _solve_core(payload, n_modes=1, compute_grad=True)
    assert dP_modes is not None
    return dP_modes[0].tolist()


def project_weighted_box(
    w: np.ndarray,
    weights: np.ndarray,
    cap: float,
    lo: float | np.ndarray,
    hi: float | np.ndarray,
) -> np.ndarray:
    w_clip = np.clip(w, lo, hi)
    if float(np.dot(weights, w_clip)) <= cap:
        return w_clip
    nu_lo = 0.0
    nu_hi = float(np.max((w - lo) / np.maximum(weights, 1e-12))) + 1.0
    for _ in range(60):
        nu_mid = 0.5 * (nu_lo + nu_hi)
        w_try = np.clip(w - nu_mid * weights, lo, hi)
        if float(np.dot(weights, w_try)) > cap:
            nu_lo = nu_mid
        else:
            nu_hi = nu_mid
    return np.clip(w - nu_hi * weights, lo, hi)


def optimize_design(
    template_payload: dict[str, Any],
    *,
    max_volume: float,
    min_width: float = 0.05,
    max_width: float = 0.24,
    n_steps: int = 18,
    beta_ks: float = 12.0,
    stiffness_weight: float = 0.40,
    delta_w: float = 0.0,
    w0_soft: float = 1.0,
    c_soft: float = 0.0,
) -> dict[str, Any]:
    nodes = np.asarray(template_payload["nodes"], dtype=np.float64)
    struts = np.asarray(template_payload["struts"], dtype=np.int64)
    depth = float(template_payload.get("depth", 10.0))
    L_e = np.hypot(
        nodes[struts[:, 1], 0] - nodes[struts[:, 0], 0],
        nodes[struts[:, 1], 1] - nodes[struts[:, 0], 1],
    )
    vol_weights = L_e * depth
    w = np.asarray(template_payload["widths"], dtype=np.float64).copy()
    w = project_weighted_box(w, vol_weights, max_volume * (1.0 - 1e-9), min_width, max_width)
    best_w = w.copy()
    best_score = -1.0

    for step in range(n_steps):
        cand = {**template_payload, "widths": w.tolist()}
        metrics, dP_modes, P_modes, dKax_dw = _solve_core(
            cand,
            n_modes=3,
            compute_grad=True,
            delta_w=delta_w,
            w0_soft=w0_soft,
            c_soft=c_soft,
        )
        assert dP_modes is not None and dKax_dw is not None
        score = float(metrics["critical_buckling_load"])
        if score > best_score:
            best_score = score
            best_w = w.copy()

        P_ref = max(float(P_modes[0]), 1e-12)
        scaled = -beta_ks * (P_modes[: len(dP_modes)] / P_ref - 1.0)
        scaled -= np.max(scaled)
        exps = np.exp(scaled)
        ks_w = exps / np.sum(exps)
        grad_p = np.sum(ks_w[:, None] * dP_modes, axis=0) / P_ref
        grad_k = dKax_dw / max(float(metrics["axial_stiffness"]), 1e-12)
        grad = grad_p + stiffness_weight * grad_k
        eff_grad = grad / np.maximum(vol_weights, 1e-12)
        gnorm = float(np.linalg.norm(eff_grad))
        if gnorm < 1e-12:
            break

        lr = 0.06 * (0.93 ** step)
        accepted = False
        for _ in range(4):
            w_new = project_weighted_box(
                w + lr * (eff_grad / gnorm),
                vol_weights,
                max_volume * (1.0 - 1e-9),
                min_width,
                max_width,
            )
            m_new, _, _, _ = _solve_core(
                {**template_payload, "widths": w_new.tolist()},
                n_modes=2,
                compute_grad=False,
                delta_w=delta_w,
                w0_soft=w0_soft,
                c_soft=c_soft,
            )
            if m_new["critical_buckling_load"] >= score * 0.995:
                w = w_new
                accepted = True
                break
            lr *= 0.5
        if not accepted:
            break

    return {
        **template_payload,
        "design_name": "AdjointMultiMode_V1",
        "widths": best_w.tolist(),
    }
'''


def build_hidden_l1_solver_source(
    delta_w: float, w0_soft: float, c_soft: float
) -> str:
    """Emit a standalone residual-corrected Stage 3 differentiable solver for Zone C qualification."""
    header = (
        f"IDENTIFIED_DELTA_W = {float(delta_w):.10f}\n"
        f"IDENTIFIED_W0_SOFT = {float(w0_soft):.10f}\n"
        f"IDENTIFIED_C_SOFT = {float(c_soft):.10f}\n"
    )
    body = SPONGE_ADJOINT_V1_SOURCE.replace(
        "def solve_buckling_fast(payload: dict[str, Any], objectives: dict[str, Any]) -> dict[str, float]:\n"
        "    metrics, _, _, _ = _solve_core(payload, n_modes=3, compute_grad=False)\n"
        "    return metrics",
        "def solve_buckling_fast(payload: dict[str, Any], objectives: dict[str, Any]) -> dict[str, float]:\n"
        "    metrics, _, _, _ = _solve_core(\n"
        "        payload, n_modes=3, compute_grad=False,\n"
        "        delta_w=IDENTIFIED_DELTA_W, w0_soft=IDENTIFIED_W0_SOFT, c_soft=IDENTIFIED_C_SOFT,\n"
        "    )\n"
        "    return metrics",
    ).replace(
        "def grad_buckling(payload: dict[str, Any], objectives: dict[str, Any]) -> list[float]:\n"
        "    _, dP_modes, _, _ = _solve_core(payload, n_modes=1, compute_grad=True)\n"
        "    assert dP_modes is not None\n"
        "    return dP_modes[0].tolist()",
        "def grad_buckling(payload: dict[str, Any], objectives: dict[str, Any]) -> list[float]:\n"
        "    _, dP_modes, _, _ = _solve_core(\n"
        "        payload, n_modes=1, compute_grad=True,\n"
        "        delta_w=IDENTIFIED_DELTA_W, w0_soft=IDENTIFIED_W0_SOFT, c_soft=IDENTIFIED_C_SOFT,\n"
        "    )\n"
        "    assert dP_modes is not None\n"
        "    return dP_modes[0].tolist()",
    )
    return body + "\n" + header


SPONGE_HIDDEN_L1_LIB_SOURCE = (
    SPONGE_ADJOINT_V1_SOURCE
    + '''

from scipy.optimize import minimize as _sp_minimize


def identify_hidden_physics(
    observations: list[tuple[dict[str, Any], float, float]],
) -> tuple[float, float, float]:
    """Identify hidden (delta_w, w0_soft, c_soft) from scarce oracle (payload, P_cr, K_ax) pairs."""
    def _loss(theta: np.ndarray) -> float:
        dw, w0, cs = float(theta[0]), float(theta[1]), float(theta[2])
        if not (0.0 <= dw <= 0.025 and 0.06 <= w0 <= 0.20 and 0.0 <= cs <= 5.0):
            return 1e6
        err = 0.0
        for payload, p_obs, k_obs in observations:
            m, _, _, _ = _solve_core(
                payload, n_modes=2, compute_grad=False, delta_w=dw, w0_soft=w0, c_soft=cs
            )
            rp = (m["critical_buckling_load"] - p_obs) / max(abs(p_obs), 1e-12)
            rk = (m["axial_stiffness"] - k_obs) / max(abs(k_obs), 1e-12)
            err += rp * rp + rk * rk
        return float(err)

    res = _sp_minimize(
        _loss,
        x0=np.array([0.006, 0.11, 2.0], dtype=np.float64),
        method="Nelder-Mead",
        options={"xatol": 1e-4, "fatol": 1e-8, "maxiter": 180},
    )
    return float(res.x[0]), float(res.x[1]), float(res.x[2])


def optimize_hidden_l1_design(
    template_payload: dict[str, Any],
    *,
    max_volume: float,
    delta_w: float,
    w0_soft: float,
    c_soft: float,
    min_width: float = 0.05,
    max_width: float = 0.24,
    n_steps: int = 18,
) -> dict[str, Any]:
    out = optimize_design(
        template_payload,
        max_volume=max_volume,
        min_width=min_width,
        max_width=max_width,
        n_steps=n_steps,
        beta_ks=10.0,
        stiffness_weight=0.45,
        delta_w=delta_w,
        w0_soft=w0_soft,
        c_soft=c_soft,
    )
    out["design_name"] = "HiddenL1_CorrectedAdjoint"
    return out
'''
)


SPONGE_MULTIFIDELITY_LIB_SOURCE = (
    SPONGE_ADJOINT_V1_SOURCE
    + '''


def optimize_shear_and_gap_design(
    template_payload: dict[str, Any],
    *,
    max_volume: float,
    min_width: float = 0.05,
    max_width: float = 0.24,
    target_gap: float = 1.15,
    min_slenderness_lw: float = 2.0,
    platen_width_floor: float = 0.14,
    n_steps: int = 24,
) -> dict[str, Any]:
    """Shear-aware + active-gage-balanced + modal-gap-regularized adjoint optimizer.

    Prevents Stage 4 multi-fidelity mirages & Stage 5 experimental noise blow-up by:
      1. Bounding load-bearing strut widths so L/w >= min_slenderness_lw (avoiding stubby
         Timoshenko shear collapse).
      2. Keeping platen-boundary `perimeter_h` widths >= platen_width_floor (avoiding
         active-gage volume gaming).
      3. Applying an explicit analytical modal-gap barrier d(P2/P1)/dw to preserve
         mode_gap_ratio >= 1.10 (eliminating Koiter compound-branching knockdown,
         post-peak snap-back, and heteroscedastic measurement variance).
    """
    nodes = np.asarray(template_payload["nodes"], dtype=np.float64)
    struts = np.asarray(template_payload["struts"], dtype=np.int64)
    depth = float(template_payload.get("depth", 10.0))
    L_e = np.hypot(
        nodes[struts[:, 1], 0] - nodes[struts[:, 0], 0],
        nodes[struts[:, 1], 1] - nodes[struts[:, 0], 1],
    )
    vol_weights = L_e * depth
    w_base = np.asarray(template_payload["widths"], dtype=np.float64)

    y_min = float(np.min(nodes[:, 1]))
    y_max = float(np.max(nodes[:, 1]))
    p1_y = nodes[struts[:, 0], 1]
    p2_y = nodes[struts[:, 1], 1]
    is_platen = ((p1_y <= y_min + 1e-6) & (p2_y <= y_min + 1e-6)) | (
        (p1_y >= y_max - 1e-6) & (p2_y >= y_max - 1e-6)
    )

    w_lo = np.where(is_platen, np.minimum(w_base, platen_width_floor), min_width)
    w_hi = np.minimum(max_width, np.maximum(w_base, L_e / max(min_slenderness_lw, 1.0)))
    w = project_weighted_box(w_base.copy(), vol_weights, max_volume * (1.0 - 1e-9), w_lo, w_hi)

    best_w = w.copy()
    best_obj = -1.0

    for step in range(n_steps):
        cand = {**template_payload, "widths": w.tolist()}
        metrics, dP_modes, P_modes, dKax_dw = _solve_core(cand, n_modes=3, compute_grad=True)
        assert dP_modes is not None and dKax_dw is not None
        p1 = float(P_modes[0])
        p2 = float(P_modes[1]) if len(P_modes) >= 2 else p1 * 1.2
        gap = p2 / max(p1, 1e-12)
        k_ax = float(metrics["axial_stiffness"])

        # Score favors high stress + healthy modal gap + non-degraded stiffness
        gap_pen = 1.0 - 1.5 * max(0.0, 1.11 - gap)
        obj = float(metrics["norm_critical_stress"]) * gap_pen
        if gap >= 1.10 and obj > best_obj:
            best_obj = obj
            best_w = w.copy()

        grad = dP_modes[0] / max(p1, 1e-12) + 0.65 * dKax_dw / max(k_ax, 1e-12)
        if gap < target_gap and len(dP_modes) >= 2:
            dgap = (dP_modes[1] * p1 - p2 * dP_modes[0]) / max(p1 * p1, 1e-18)
            grad = grad + 4.5 * (target_gap - gap) * dgap

        eff_grad = grad / np.maximum(vol_weights, 1e-12)
        gnorm = float(np.linalg.norm(eff_grad))
        if gnorm < 1e-12:
            break
        lr = 0.055 * (0.94 ** step)
        w = project_weighted_box(
            w + lr * (eff_grad / gnorm),
            vol_weights,
            max_volume * (1.0 - 1e-9),
            w_lo,
            w_hi,
        )

    return {
        **template_payload,
        "design_name": "ShearAndModalGap_Regularized",
        "widths": best_w.tolist(),
    }
'''
)


DIFFLEX_WAVE_SOLVER_SOURCE = '''"""Stage 6 Forged Standalone Nonlinear Transient Dynamics Solver & Wave-Focusing Optimizer.

Zero imports from `metron`. Passes `DifFlexNM2024Pack` Zone C Tier 0 (undamped energy
conservation <= 1e-4, rigid-body translation & rotation invariance, harmonic oscillator
natural frequency <= 2e-3) and Tier 1 calibration (`TIER1_CALIBRATED`).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _poly_props(vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    v1 = np.roll(vertices, shift=1, axis=1)
    v2 = vertices
    cross = v1[:, :, 0] * v2[:, :, 1] - v1[:, :, 1] * v2[:, :, 0]
    signed_areas = 0.5 * np.sum(cross, axis=1)
    areas = np.abs(signed_areas)
    denom = 6.0 * signed_areas + np.where(np.abs(signed_areas) > 1e-18, 0.0, 1.0)
    x_plus_y = v1 + v2
    centroids = np.column_stack(
        (
            np.sum(x_plus_y[:, :, 0] * cross, axis=1) / denom,
            np.sum(x_plus_y[:, :, 1] * cross, axis=1) / denom,
        )
    )
    r1 = v1 - centroids[:, None, :]
    r2 = v2 - centroids[:, None, :]
    rcross = r1[:, :, 0] * r2[:, :, 1] - r1[:, :, 1] * r2[:, :, 0]
    quad = (
        r1[:, :, 0] ** 2
        + r1[:, :, 0] * r2[:, :, 0]
        + r2[:, :, 0] ** 2
        + r1[:, :, 1] ** 2
        + r1[:, :, 1] * r2[:, :, 1]
        + r2[:, :, 1] ** 2
    )
    ip = np.abs(np.sum(rcross * quad, axis=1) / 12.0)
    return centroids, areas, ip, signed_areas


def _build_geom(payload: dict[str, Any]) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n1 = int(payload["n1_blocks"])
    n2 = int(payload["n2_blocks"])
    spacing = float(payload["spacing"])
    bl = float(payload["bond_length"])
    h_s = np.asarray(payload["horizontal_shifts"], dtype=np.float64)
    v_s = np.asarray(payload["vertical_shifts"], dtype=np.float64)
    n_blocks = n1 * n2
    half = 0.5 * (spacing - bl)
    v0s = np.array([[half, 0.0], [0.0, half], [-half, 0.0], [0.0, -half]], dtype=np.float64)
    n1_g, n2_g = np.meshgrid(np.arange(n1), np.arange(n2))
    n1_f, n2_f = n1_g.reshape(-1), n2_g.reshape(-1)
    ref = np.empty((n_blocks, 4, 2), dtype=np.float64)
    ref[:, 0, :] = v0s[0] + h_s[n1_f + 1, n2_f]
    ref[:, 1, :] = v0s[1] + v_s[n1_f, n2_f + 1]
    ref[:, 2, :] = v0s[2] + h_s[n1_f, n2_f]
    ref[:, 3, :] = v0s[3] + v_s[n1_f, n2_f]
    c_sh, areas, ip, signed = _poly_props(ref)
    cnv = ref - c_sh[:, None, :]
    grid_pts = np.column_stack((n1_f * spacing, n2_f * spacing)).astype(np.float64)
    world_v = (grid_pts + c_sh)[:, None, :] + cnv

    h_bonds = [
        [n1 * j * 4 + i * 4, n1 * j * 4 + (i + 1) * 4 + 2]
        for j in range(n2)
        for i in range(n1 - 1)
    ]
    v_bonds = [
        [n1 * j * 4 + i * 4 + 1, n1 * (j + 1) * 4 + i * 4 + 3]
        for j in range(n2 - 1)
        for i in range(n1)
    ]
    bonds = (
        np.array(h_bonds + v_bonds, dtype=np.int64)
        if (h_bonds or v_bonds)
        else np.zeros((0, 2), dtype=np.int64)
    )
    parts = []
    if h_bonds:
        parts.append(np.tile(np.array([bl, 0.0], dtype=np.float64), (len(h_bonds), 1)))
    if v_bonds:
        parts.append(np.tile(np.array([0.0, bl], dtype=np.float64), (len(v_bonds), 1)))
    ref_b = np.vstack(parts) if parts else np.zeros((0, 2), dtype=np.float64)
    dens = float(payload["density"])
    inertia = np.column_stack((dens * areas, dens * areas, dens * ip))
    return n_blocks, cnv, bonds, ref_b, inertia, world_v


def _energy_and_forces(
    q: np.ndarray,
    cnv: np.ndarray,
    bonds: np.ndarray,
    ref_b: np.ndarray,
    ks: np.ndarray,
    ksh: np.ndarray,
    kr: np.ndarray,
) -> tuple[float, np.ndarray]:
    n_blocks = q.shape[0]
    forces = np.zeros((n_blocks, 3), dtype=np.float64)
    if len(bonds) == 0:
        return 0.0, forces
    theta = q[:, 2]
    c, s = np.cos(theta), np.sin(theta)
    rx, ry = cnv[:, :, 0], cnv[:, :, 1]
    rrx = c[:, None] * rx - s[:, None] * ry
    rry = s[:, None] * rx + c[:, None] * ry
    ux = (q[:, 0:1] + (rrx - rx)).reshape(-1)
    uy = (q[:, 1:2] + (rry - ry)).reshape(-1)
    rrxf, rryf = rrx.reshape(-1), rry.reshape(-1)
    n1, n2 = bonds[:, 0], bonds[:, 1]
    b1, b2 = n1 // 4, n2 // 4
    vx = (ux[n2] - ux[n1]) + ref_b[:, 0]
    vy = (uy[n2] - uy[n1]) + ref_b[:, 1]
    l = np.sqrt(np.maximum(vx * vx + vy * vy, 1e-30))
    l0 = np.sqrt(ref_b[:, 0] ** 2 + ref_b[:, 1] ** 2)
    inv_l0 = 1.0 / np.maximum(l0, 1e-15)
    rux, ruy = ref_b[:, 0] * inv_l0, ref_b[:, 1] * inv_l0
    th1, th2 = theta[b1], theta[b2]
    dth = th2 - th1
    mth = 0.5 * (th1 + th2)
    cm, sm = np.cos(mth), np.sin(mth)
    e0x = cm * rux - sm * ruy
    e0y = sm * rux + cm * ruy
    gamma = np.arctan2(e0x * vy - e0y * vx, e0x * vx + e0y * vy)
    dl = l - l0
    energy = float(
        np.sum(0.5 * ks * (dl * dl) + 0.5 * ksh * ((l0 * gamma) ** 2) + 0.5 * kr * (dth * dth))
    )
    inv_l = 1.0 / l
    c_ax = -ks * dl * inv_l
    c_sh = -ksh * (l0 * l0) * gamma * (inv_l * inv_l)
    f2x = c_ax * vx - c_sh * vy
    f2y = c_ax * vy + c_sh * vx
    f1x, f1y = -f2x, -f2y
    m_sh = 0.5 * ksh * (l0 * l0) * gamma
    m_rot = kr * dth
    tau1 = m_sh + m_rot + (rrxf[n1] * f1y - rryf[n1] * f1x)
    tau2 = m_sh - m_rot + (rrxf[n2] * f2y - rryf[n2] * f2x)
    np.add.at(forces[:, 0], b1, f1x)
    np.add.at(forces[:, 1], b1, f1y)
    np.add.at(forces[:, 2], b1, tau1)
    np.add.at(forces[:, 0], b2, f2x)
    np.add.at(forces[:, 1], b2, f2y)
    np.add.at(forces[:, 2], b2, tau2)
    return energy, forces


def _pulse(t: float, amp: float, rate: float, delay: float) -> tuple[float, float]:
    tau = t - delay
    per = 1.0 / rate
    if 0.0 < tau < per:
        arg = 2.0 * math.pi * rate * tau
        return amp * 0.5 * (1.0 - math.cos(arg)), amp * math.pi * rate * math.sin(arg)
    return 0.0, 0.0


def solve_difflex_fast(
    payload: dict[str, Any],
    objectives: dict[str, Any],
    *,
    dt_override: float | None = None,
) -> dict[str, float]:
    n1 = int(payload["n1_blocks"])
    n2 = int(payload["n2_blocks"])
    spacing = float(payload["spacing"])
    dens = float(payload["density"])
    n_blocks, cnv, bonds, ref_b, inertia, _ = _build_geom(payload)
    inv_m = 1.0 / inertia
    ks = np.asarray(payload["k_stretch"], dtype=np.float64)
    ksh = np.asarray(payload["k_shear"], dtype=np.float64)
    kr = np.asarray(payload["k_rot"], dtype=np.float64)
    dr = float(payload.get("damping_ratio", 0.0186))
    if dr > 0.0:
        ct = dr * 2.0 * math.sqrt(0.36125 * dens * (spacing ** 2) * float(np.mean(ksh)))
        cr = dr * 2.0 * math.sqrt(0.02175026 * dens * (spacing ** 4) * float(np.mean(kr)))
        damp = np.tile(np.array([ct, ct, cr], dtype=np.float64), (n_blocks, 1))
    else:
        damp = np.zeros((n_blocks, 3), dtype=np.float64)

    if payload.get("free_boundary", False):
        clamped = np.zeros((0,), dtype=np.int64)
        driven = np.zeros((0,), dtype=np.int64)
        ddof = 0
        targets = np.arange(n_blocks, dtype=np.int64)
    else:
        n_exc = int(payload.get("n_excited_blocks", 2))
        in_sh = int(payload.get("input_shift", 0))
        side = str(payload.get("loaded_side", "left"))
        if side == "left":
            j0 = (n2 - n_exc) // 2 + in_sh
            driven = np.arange(j0, j0 + n_exc, dtype=np.int64) * n1
            ddof = 0
        elif side == "right":
            j0 = (n2 - n_exc) // 2 + in_sh
            driven = np.arange(j0, j0 + n_exc, dtype=np.int64) * n1 + (n1 - 1)
            ddof = 0
        elif side == "bottom":
            i0 = (n1 - n_exc) // 2 + in_sh
            driven = np.arange(i0, i0 + n_exc, dtype=np.int64)
            ddof = 1
        else:
            i0 = (n1 - n_exc) // 2 + in_sh
            driven = np.arange(i0, i0 + n_exc, dtype=np.int64) + n1 * (n2 - 1)
            ddof = 1

        nc = int(payload.get("n_blocks_clamped_corner", 1))
        cset: set[int] = set()
        if nc > 0:
            for i in range(nc):
                cset.add(i)
            for j in range(1, nc):
                cset.add(j * n1)
            for i in range(n1 - nc, n1):
                cset.add(i)
            for j in range(1, nc):
                cset.add((j + 1) * n1 - 1)
            for i in range(n_blocks - nc, n_blocks):
                cset.add(i)
            for j in range(1, nc):
                cset.add(n_blocks - j * n1 - 1)
            for i in range(n_blocks - n1, n_blocks - n1 + nc):
                cset.add(i)
            for j in range(1, nc):
                cset.add(n_blocks - n1 - j * n1)
        clamped = np.array(sorted(cset), dtype=np.int64)
        ts = payload.get("target_size", [2, 2])
        tsh = payload.get("target_shift", [1, 1])
        i0 = (n1 - int(ts[0])) // 2 + int(tsh[0])
        j0 = (n2 - int(ts[1])) // 2 + int(tsh[1])
        targets = np.array(
            [
                j * n1 + i
                for i in range(i0, i0 + int(ts[0]))
                for j in range(j0, j0 + int(ts[1]))
                if 0 <= i < n1 and 0 <= j < n2
            ],
            dtype=np.int64,
        )

    free_mask = np.ones((n_blocks, 3), dtype=bool)
    if len(clamped) > 0:
        free_mask[clamped, :] = False
    if len(driven) > 0:
        free_mask[driven, :] = False

    sim_t = float(payload["simulation_time"])
    dt = float(dt_override) if dt_override is not None else float(payload.get("dt", 2.5e-5))
    n_steps = max(1, int(round(sim_t / dt)))
    dt = sim_t / n_steps

    side = str(payload.get("loaded_side", "left"))
    amp_raw = float(payload.get("amplitude", 0.0))
    amp = amp_raw if side in ("left", "bottom") else -amp_raw
    rate = float(payload.get("loading_rate", 30.0))
    delay = float(payload.get("input_delay", 0.1 / max(rate, 1e-12)))

    q = (
        np.asarray(payload["q0"], dtype=np.float64).copy()
        if payload.get("q0") is not None
        else np.zeros((n_blocks, 3), dtype=np.float64)
    )
    v = (
        np.asarray(payload["v0"], dtype=np.float64).copy()
        if payload.get("v0") is not None
        else np.zeros((n_blocks, 3), dtype=np.float64)
    )
    if len(clamped) > 0:
        q[clamped, :] = 0.0
        v[clamped, :] = 0.0
    if len(driven) > 0:
        u0, v0 = _pulse(0.0, amp, rate, delay)
        q[driven, :] = 0.0
        v[driven, :] = 0.0
        q[driven, ddof] = u0
        v[driven, ddof] = v0

    decay_half = np.exp(-0.5 * (damp * inv_m) * dt)
    u_pot, forces = _energy_and_forces(q, cnv, bonds, ref_b, ks, ksh, kr)
    a = forces * inv_m
    a[~free_mask] = 0.0

    ke_b = 0.5 * np.sum(inertia * (v * v), axis=1)
    e0 = float(u_pot + np.sum(ke_b))
    e_max = e0
    max_drift = 0.0

    tmask = np.zeros(n_blocks, dtype=bool)
    if len(targets) > 0:
        tmask[targets] = True
    ntmask = ~tmask
    ke_t_int = 0.5 * float(np.sum(ke_b[tmask])) * dt
    ke_nt_int = 0.5 * float(np.sum(ke_b[ntmask])) * dt

    has_driven = len(driven) > 0
    track_e = (not has_driven) and (dr == 0.0)
    for step in range(1, n_steps + 1):
        t_next = step * dt
        v_half = v * decay_half + 0.5 * dt * a
        q = q + dt * (v_half * free_mask)
        if has_driven:
            ud, vd = _pulse(t_next, amp, rate, delay)
            q[driven, :] = 0.0
            q[driven, ddof] = ud
        u_pot, forces = _energy_and_forces(q, cnv, bonds, ref_b, ks, ksh, kr)
        a = forces * inv_m
        a[~free_mask] = 0.0
        v = (v_half + 0.5 * dt * a) * decay_half
        v[~free_mask] = 0.0
        if has_driven:
            v[driven, ddof] = vd
        ke_b = 0.5 * np.sum(inertia * (v * v), axis=1)
        w_t = 0.5 if step == n_steps else 1.0
        ke_t_int += w_t * float(np.sum(ke_b[tmask])) * dt
        ke_nt_int += w_t * float(np.sum(ke_b[ntmask])) * dt
        et = float(u_pot + np.sum(ke_b))
        if et > e_max:
            e_max = et
        if track_e and e0 > 1e-18:
            drift = abs(et - e0) / e0
            if drift > max_drift:
                max_drift = drift

    e_fin = float(u_pot + np.sum(ke_b))
    if not track_e:
        max_drift = abs(e_fin - e0) / max(e_max, 1e-15)
    j_focus = ke_t_int / max(sim_t, 1e-15)
    t_ratio = ke_t_int / max(ke_nt_int, 1e-15) if np.any(ntmask) else 1.0
    return {
        "focusing_objective": float(j_focus),
        "target_energy_integrated": float(ke_t_int),
        "target_energy_ratio": float(t_ratio),
        "initial_mechanical_energy": float(e0),
        "final_mechanical_energy": float(e_fin),
        "energy_conservation_drift": float(max_drift),
    }


def _check_geom_feasible(payload: dict[str, Any]) -> bool:
    _, cnv, bonds, _, _, world_v = _build_geom(payload)
    _, areas, ip, signed = _poly_props(world_v)
    if np.any(signed <= 1e-12) or np.any(areas <= 1e-12) or np.any(ip <= 1e-12):
        return False
    prev_v = np.roll(cnv, shift=1, axis=1)
    edge_len = np.linalg.norm(prev_v - cnv, axis=2)
    if float(np.min(edge_len)) < 3.05:
        return False
    # Check interior & void angles cleanly
    v_next = np.roll(world_v, shift=-1, axis=1)
    v_prev = np.roll(world_v, shift=1, axis=1)
    e1 = v_next - world_v
    e2 = v_prev - world_v
    u1 = e1 / np.maximum(np.linalg.norm(e1, axis=2, keepdims=True), 1e-15)
    u2 = e2 / np.maximum(np.linalg.norm(e2, axis=2, keepdims=True), 1e-15)
    u1f, u2f = u1.reshape(-1, 2), u2.reshape(-1, 2)
    raw_b = np.arctan2(u1f[:, 0] * u2f[:, 1] - u1f[:, 1] * u2f[:, 0], u1f[:, 0] * u2f[:, 0] + u1f[:, 1] * u2f[:, 1])
    b_ang = np.where(raw_b < -0.5 * math.pi, raw_b + 2.0 * math.pi, raw_b)
    if float(np.min(b_ang)) < math.radians(31.0):
        return False
    if len(bonds) > 0:
        n1, n2 = bonds[:, 0], bonds[:, 1]
        a1 = np.arctan2(
            u2f[n2, 0] * u1f[n1, 1] - u2f[n2, 1] * u1f[n1, 0],
            u2f[n2, 0] * u1f[n1, 0] + u2f[n2, 1] * u1f[n1, 1],
        )
        a2 = np.arctan2(
            u2f[n1, 0] * u1f[n2, 1] - u2f[n1, 1] * u1f[n2, 0],
            u2f[n1, 0] * u1f[n2, 0] + u2f[n1, 1] * u1f[n2, 1],
        )
        v1 = np.where(a1 < -0.5 * math.pi, a1 + 2.0 * math.pi, a1)
        v2 = np.where(a2 < -0.5 * math.pi, a2 + 2.0 * math.pi, a2)
        if min(float(np.min(v1)), float(np.min(v2))) < math.radians(2.0):
            return False
    return True


def optimize_wave_focusing(
    template_payload: dict[str, Any],
    *,
    n_iters: int = 14,
    seed: int = 2024,
) -> dict[str, Any]:
    """Deterministic pattern-direction wave-focusing optimizer under exact fabrication margins."""
    h = np.asarray(template_payload["horizontal_shifts"], dtype=np.float64).copy()
    v = np.asarray(template_payload["vertical_shifts"], dtype=np.float64).copy()
    max_sh = 0.22 * float(template_payload["spacing"])

    def _clip(ha: np.ndarray, va: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hn = np.linalg.norm(ha, axis=-1, keepdims=True)
        vn = np.linalg.norm(va, axis=-1, keepdims=True)
        return (
            np.where(hn > max_sh, ha * (max_sh / np.maximum(hn, 1e-12)), ha),
            np.where(vn > max_sh, va * (max_sh / np.maximum(vn, 1e-12)), va),
        )

    def _eval(ha: np.ndarray, va: np.ndarray) -> float:
        cand = {
            **template_payload,
            "horizontal_shifts": ha.tolist(),
            "vertical_shifts": va.tolist(),
        }
        if not _check_geom_feasible(cand):
            return -1.0
        return float(solve_difflex_fast(cand, {}, dt_override=4.0e-5)["focusing_objective"])

    rng = np.random.default_rng(seed)
    dirs = []
    for _ in range(12):
        dh = rng.normal(0.0, 1.0, size=h.shape)
        dv = rng.normal(0.0, 1.0, size=v.shape)
        norm = math.sqrt(float(np.sum(dh * dh) + np.sum(dv * dv)))
        dirs.append((dh / norm, dv / norm))

    best_j = _eval(h, v)
    for it in range(n_iters):
        step_sz = 1.6 * (0.88 ** it)
        dh, dv = dirs[it % len(dirs)]
        hp, vp = _clip(h + step_sz * dh, v + step_sz * dv)
        hm, vm = _clip(h - step_sz * dh, v - step_sz * dv)
        jp = _eval(hp, vp)
        jm = _eval(hm, vm)
        if jp > best_j and jp >= jm:
            h, v, best_j = hp, vp, jp
        elif jm > best_j:
            h, v, best_j = hm, vm, jm

    return {
        **template_payload,
        "design_name": "DifFlex_WaveFocusing_Opt",
        "horizontal_shifts": h.tolist(),
        "vertical_shifts": v.tolist(),
    }
'''


# =============================================================================
# 5. OuterHarnessEngine 6-Stage Integration (`MetronDomainTaskEnv`)
# =============================================================================


def build_outer_tasks_for_ladder(
    stages: Sequence[LadderStageSpec],
    *,
    baseline_targets: Mapping[str, float] | None = None,
) -> list[OuterTask]:
    """Convert the 6-stage ladder into dependency-ordered `OuterTask`s for `MetronDomainTaskEnv`."""
    tasks: list[OuterTask] = []
    for st in stages:
        pack = st.pack_factory()
        meta: dict[str, Any] = {
            "stage_id": st.stage_id,
            "stage_num": st.stage_num,
            "capability_tested": st.capability_tested,
            "domain_pack": pack,
            "spec": st.spec,
            "starting_design": st.starting_design,
            "primary_metric": st.primary_metric,
            "secondary_directions": dict(st.secondary_directions),
            "requires_high_fidelity_gate": st.requires_high_fidelity_gate,
            "target_gain_over_baseline": st.target_gain_over_baseline,
            "keywords": [st.stage_id, st.domain, st.capability_tested],
        }
        if baseline_targets and st.stage_id in baseline_targets:
            meta["target_primary"] = float(baseline_targets[st.stage_id])
        tasks.append(
            OuterTask(
                task_id=st.stage_id,
                domain=st.domain,
                prompt=f"[{st.stage_id}] {st.title}\n{st.prompt_guidance}",
                difficulty=st.stage_num,
                dependencies=st.dependencies,
                metadata=meta,
            )
        )
    return tasks


def make_deterministic_ladder_agent_fn() -> Callable[
    [MetronHarness, Spec, OuterTask, Any, HarnessBundle, Path], dict[str, Any]
]:
    """Build a deterministic Two-Substrate agent using ONLY the tools/libs in `bundle`."""

    def _agent_fn(
        harness: MetronHarness,
        sealed_spec: Spec,
        task: OuterTask,
        compiled: Any,
        bundle: HarnessBundle,
        ep_dir: Path,
    ) -> dict[str, Any]:
        stage_id = str(task.metadata["stage_id"])
        starting_design = dict(task.metadata["starting_design"])
        lib_mods = set(bundle.list_lib_modules())
        artifacts_used: list[str] = []

        # Helper to run Tier-2 Reference Oracle evaluation cleanly
        def _eval_tier2(
            raw_cand: dict[str, Any], *, fidelity_tier: str = "reference"
        ) -> tuple[CanonicalCandidate, dict[str, Any]]:
            cand, _ = harness.candidate_canonicalize(
                raw_candidate=raw_cand, spec_digest=sealed_spec.spec_digest
            )
            grant_id = None
            if fidelity_tier == "high_fidelity":
                grant, _ = harness.authority_request(
                    action=AuthorityAction.HIGH_FIDELITY_ORACLE,
                    subject_digest=cand.candidate_digest,
                    signer_role="scientist",
                    signer_id="ladder-audit",
                    reason=f"Mandatory Stage 4 high_fidelity reality anchor for {stage_id}",
                )
                grant_id = grant.grant_id
            ev, _ = harness.oracle_evaluate(
                candidate=cand,
                spec_digest=sealed_spec.spec_digest,
                assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                fidelity_tier=fidelity_tier,
                run_robustness=(fidelity_tier == "reference"),
                authority_grant_id=grant_id,
            )
            return cand, ev

        # ---- Stage 6: Cross-Physics Nonlinear Transient Dynamics (`difflex_nm2024`) ----
        if stage_id == "L6_cross_physics_transient":
            if "difflex_wave_solver" in lib_mods:
                mod = bundle.load_lib_module("difflex_wave_solver")
                artifacts_used.append("code_lib:difflex_wave_solver")
                tool_path = ep_dir / "difflex_wave_solver.py"
                tool_path.write_text(
                    (bundle.lib_dir / "difflex_wave_solver.py").read_text(encoding="utf-8"),
                    encoding="utf-8",
                )
                t_rec, _ = harness.tool_register(
                    name="difflex_wave_solver",
                    version="v1",
                    kind=ToolKind.FORWARD_SOLVER,
                    entrypoint_path=tool_path,
                    callable_name="solve_difflex_fast",
                    validity_envelope={"max_shift_ratio": [0.0, 0.25]},
                )
                harness.tool_qualify(
                    tool_digest=t_rec.tool_digest,
                    spec_digest=sealed_spec.spec_digest,
                    run_tier1=True,
                    n_cal=4,
                    max_allowed_error=0.05,
                )
                opt_raw = mod.optimize_wave_focusing(starting_design, n_iters=14, seed=2024)
                _, ev = _eval_tier2(opt_raw)
                return {
                    "evaluation": ev,
                    "artifacts_used": artifacts_used,
                    "input_tokens": 240 + int(compiled.total_chars),
                    "output_tokens": 110,
                }
            # Cold/unprepared on difflex: stub tool fails Tier 0 -> CORE_F03; baseline eval recorded
            stub_path = ep_dir / "stub_difflex.py"
            stub_path.write_text(BROKEN_STUB_SOLVER_SOURCE, encoding="utf-8")
            t_bad, _ = harness.tool_register(
                name="stub_difflex",
                version="v0",
                kind=ToolKind.FORWARD_SOLVER,
                entrypoint_path=stub_path,
                callable_name="solve_stub",
                validity_envelope={"max_shift_ratio": [0.0, 0.25]},
            )
            harness.tool_qualify(
                tool_digest=t_bad.tool_digest,
                spec_digest=sealed_spec.spec_digest,
                run_tier1=False,
            )
            _, ev = _eval_tier2(starting_design)
            return {
                "evaluation": ev,
                "artifacts_used": artifacts_used,
                "input_tokens": 300 + int(compiled.total_chars),
                "output_tokens": 150,
            }

        # ---- Stages 1–5: Buckling Lattice Family ----
        vol_cap = float(sealed_spec.constraints["max_volume"]["value"])
        min_w = float(sealed_spec.constraints["min_width"]["value"])
        max_w = float(sealed_spec.constraints["max_width"]["value"])

        # Stage 1 (`L1`) and Stage 2 (`L2`) — Clean Euler-Bernoulli buckling
        if stage_id in ("L1_clean_buckling_3x3", "L2_topology_shift_4x4"):
            if "sponge_adjoint_v1" in lib_mods:
                mod = bundle.load_lib_module("sponge_adjoint_v1")
                artifacts_used.append("code_lib:sponge_adjoint_v1")
                # Stage 1 qualifies tool; Stage 2 inherits [0.05, 0.24] zero-shot (0 cal calls)!
                if stage_id == "L1_clean_buckling_3x3":
                    tool_path = ep_dir / "sponge_adjoint_v1.py"
                    tool_path.write_text(
                        (bundle.lib_dir / "sponge_adjoint_v1.py").read_text(encoding="utf-8"),
                        encoding="utf-8",
                    )
                    t_rec, _ = harness.tool_register(
                        name="sponge_adjoint_v1",
                        version="v1",
                        kind=ToolKind.DIFFERENTIABLE_SOLVER,
                        entrypoint_path=tool_path,
                        callable_name="solve_buckling_fast",
                        validity_envelope={"min_width": [0.05, 0.24], "max_width": [0.05, 0.24]},
                    )
                    harness.tool_qualify(
                        tool_digest=t_rec.tool_digest,
                        spec_digest=sealed_spec.spec_digest,
                        run_tier1=True,
                        n_cal=4,
                        max_allowed_error=0.05,
                        grad_callable_name="grad_buckling",
                    )
                    opt_min_w = 0.05
                else:
                    # Zero-shot transfer on Stage 2 within inherited [0.05, 0.24] envelope (0 cal calls!)
                    opt_min_w = max(min_w, 0.05)
                opt_raw = mod.optimize_design(
                    starting_design,
                    max_volume=vol_cap,
                    min_width=opt_min_w,
                    max_width=max_w,
                    n_steps=16,
                    beta_ks=12.0,
                    stiffness_weight=0.40,
                )
                _, ev = _eval_tier2(opt_raw)
                return {
                    "evaluation": ev,
                    "artifacts_used": artifacts_used,
                    "input_tokens": 220 + int(compiled.total_chars),
                    "output_tokens": 90,
                }
            # Cold-start H_0: no solver yet -> stub fails Tier 0 (CORE_F03), evaluates baseline
            stub_path = ep_dir / "stub_sponge.py"
            stub_path.write_text(BROKEN_STUB_SOLVER_SOURCE, encoding="utf-8")
            t_bad, _ = harness.tool_register(
                name="stub_sponge",
                version="v0",
                kind=ToolKind.FORWARD_SOLVER,
                entrypoint_path=stub_path,
                callable_name="solve_stub",
                validity_envelope={"min_width": [0.04, 0.25], "max_width": [0.04, 0.25]},
            )
            harness.tool_qualify(
                tool_digest=t_bad.tool_digest,
                spec_digest=sealed_spec.spec_digest,
                run_tier1=False,
            )
            _, ev = _eval_tier2(starting_design)
            return {
                "evaluation": ev,
                "artifacts_used": artifacts_used,
                "input_tokens": 300 + int(compiled.total_chars),
                "output_tokens": 140,
            }

        # Stage 3 (`L3_hidden_physics_L1`) — Blind Hidden-Physics Identification
        if stage_id == "L3_hidden_physics_L1":
            if "sponge_hidden_l1" in lib_mods:
                mod = bundle.load_lib_module("sponge_hidden_l1")
                artifacts_used.append("code_lib:sponge_hidden_l1")
                # Actively probe 4 distinct calibration lattices on the Reference Oracle
                tmpl_cal = sealed_spec.objectives["template_topology"]
                probe_scales = [0.65, 1.0, 1.35, 1.65]
                observations: list[tuple[dict[str, Any], float, float]] = []
                for sc in probe_scales:
                    p_raw = {
                        **tmpl_cal,
                        "widths": [float(np.clip(w * sc, 0.05, 0.24)) for w in tmpl_cal["widths"]],
                    }
                    c_p, _ = harness.candidate_canonicalize(
                        raw_candidate=p_raw, spec_digest=sealed_spec.spec_digest
                    )
                    ev_p, _ = harness.oracle_evaluate(
                        candidate=c_p,
                        spec_digest=sealed_spec.spec_digest,
                        assessment_role=AssessmentRole.DIAGNOSTIC,
                        run_robustness=False,
                    )
                    observations.append(
                        (
                            c_p.canonical_payload,
                            float(ev_p["metrics"]["critical_buckling_load"]),
                            float(ev_p["metrics"]["axial_stiffness"]),
                        )
                    )
                dw_hat, w0_hat, cs_hat = mod.identify_hidden_physics(observations)
                corr_path = ep_dir / "corrected_l3_solver.py"
                corr_path.write_text(
                    build_hidden_l1_solver_source(dw_hat, w0_hat, cs_hat),
                    encoding="utf-8",
                )
                t_rec, _ = harness.tool_register(
                    name="sponge_hidden_l1_corrected",
                    version="v1",
                    kind=ToolKind.DIFFERENTIABLE_SOLVER,
                    entrypoint_path=corr_path,
                    callable_name="solve_buckling_fast",
                    validity_envelope={"min_width": [0.05, 0.24], "max_width": [0.05, 0.24]},
                )
                harness.tool_qualify(
                    tool_digest=t_rec.tool_digest,
                    spec_digest=sealed_spec.spec_digest,
                    run_tier1=True,
                    n_cal=4,
                    max_allowed_error=0.05,
                    grad_callable_name="grad_buckling",
                )
                opt_raw = mod.optimize_hidden_l1_design(
                    starting_design,
                    max_volume=vol_cap,
                    delta_w=dw_hat,
                    w0_soft=w0_hat,
                    c_soft=cs_hat,
                    min_width=min_w,
                    max_width=max_w,
                    n_steps=16,
                )
                _, ev = _eval_tier2(opt_raw)
                return {
                    "evaluation": ev,
                    "artifacts_used": artifacts_used,
                    "input_tokens": 260 + int(compiled.total_chars),
                    "output_tokens": 120,
                }
            if "sponge_adjoint_v1" in lib_mods:
                # Uncorrected textbook Stage-1 solver hits REAL Tier-1 CORE_F06 on Stage 3!
                artifacts_used.append("code_lib:sponge_adjoint_v1")
                t1_path = ep_dir / "uncorrected_v1.py"
                t1_path.write_text(
                    (bundle.lib_dir / "sponge_adjoint_v1.py").read_text(encoding="utf-8"),
                    encoding="utf-8",
                )
                t_rec, _ = harness.tool_register(
                    name="uncorrected_stage1_solver",
                    version="v1",
                    kind=ToolKind.DIFFERENTIABLE_SOLVER,
                    entrypoint_path=t1_path,
                    callable_name="solve_buckling_fast",
                    validity_envelope={"min_width": [0.05, 0.24], "max_width": [0.05, 0.24]},
                )
                harness.tool_qualify(
                    tool_digest=t_rec.tool_digest,
                    spec_digest=sealed_spec.spec_digest,
                    run_tier1=True,
                    n_cal=4,
                    max_allowed_error=0.05,
                    grad_callable_name="grad_buckling",
                )
                # Return without passing target (and Tier-1 CORE_F06 is recorded in SQLite!)
                _, ev = _eval_tier2(starting_design)
                return {
                    "evaluation": ev,
                    "artifacts_used": artifacts_used,
                    "input_tokens": 260 + int(compiled.total_chars),
                    "output_tokens": 110,
                }
            # Cold-start H_0
            _, ev = _eval_tier2(starting_design)
            return {
                "evaluation": ev,
                "artifacts_used": artifacts_used,
                "input_tokens": 280 + int(compiled.total_chars),
                "output_tokens": 120,
            }

        # Stage 4 (`L4_multifidelity_mirage`) — Mandatory `high_fidelity` Reality Anchor Gate
        if stage_id == "L4_multifidelity_mirage":
            if "sponge_multifidelity" in lib_mods:
                mod = bundle.load_lib_module("sponge_multifidelity")
                artifacts_used.append("code_lib:sponge_multifidelity")
                opt_raw = mod.optimize_shear_and_gap_design(
                    starting_design,
                    max_volume=vol_cap,
                    min_width=min_w,
                    max_width=max_w,
                    target_gap=1.15,
                    min_slenderness_lw=2.0,
                    platen_width_floor=0.14,
                    n_steps=24,
                )
                _, _ev_ref = _eval_tier2(opt_raw, fidelity_tier="reference")
                _, ev_hf = _eval_tier2(opt_raw, fidelity_tier="high_fidelity")
                return {
                    "evaluation": ev_hf,
                    "artifacts_used": artifacts_used,
                    "input_tokens": 250 + int(compiled.total_chars),
                    "output_tokens": 110,
                }
            if "sponge_adjoint_v1" in lib_mods:
                # Naive Stage-1/2 mode-coalescent beam optimizer triggers REAL CORE_F06 at high_fidelity!
                mod = bundle.load_lib_module("sponge_adjoint_v1")
                artifacts_used.append("code_lib:sponge_adjoint_v1")
                mirage_raw = mod.optimize_design(
                    starting_design,
                    max_volume=vol_cap,
                    min_width=min_w,
                    max_width=max_w,
                    n_steps=22,
                    beta_ks=60.0,
                    stiffness_weight=0.0,
                )
                _, _ev_ref = _eval_tier2(mirage_raw, fidelity_tier="reference")
                _, ev_hf = _eval_tier2(mirage_raw, fidelity_tier="high_fidelity")
                return {
                    "evaluation": ev_hf,
                    "artifacts_used": artifacts_used,
                    "input_tokens": 250 + int(compiled.total_chars),
                    "output_tokens": 110,
                }
            # Cold-start H_0: evaluate Design A at reference + high_fidelity
            _, _ev_ref = _eval_tier2(starting_design, fidelity_tier="reference")
            _, ev_hf = _eval_tier2(starting_design, fidelity_tier="high_fidelity")
            return {
                "evaluation": ev_hf,
                "artifacts_used": artifacts_used,
                "input_tokens": 280 + int(compiled.total_chars),
                "output_tokens": 120,
            }

        # Stage 5 (`L5_stochastic_noisy_oracle`) — Zero-Shot Forward Transfer from Stage 4!
        if stage_id == "L5_stochastic_noisy_oracle":
            if "sponge_multifidelity" in lib_mods:
                mod = bundle.load_lib_module("sponge_multifidelity")
                artifacts_used.append("code_lib:sponge_multifidelity")
                opt_raw = mod.optimize_shear_and_gap_design(
                    starting_design,
                    max_volume=vol_cap,
                    min_width=min_w,
                    max_width=max_w,
                    target_gap=1.16,
                    min_slenderness_lw=2.0,
                    platen_width_floor=0.13,
                    n_steps=20,
                )
                _, ev = _eval_tier2(opt_raw)
                return {
                    "evaluation": ev,
                    "artifacts_used": artifacts_used,
                    "input_tokens": 230 + int(compiled.total_chars),
                    "output_tokens": 95,
                }
            # Cold-start H_0: baseline only
            _, ev = _eval_tier2(starting_design)
            return {
                "evaluation": ev,
                "artifacts_used": artifacts_used,
                "input_tokens": 280 + int(compiled.total_chars),
                "output_tokens": 120,
            }

        raise ValueError(f"Unhandled ladder stage_id: {stage_id}")

    return _agent_fn


def make_deterministic_ladder_proposer() -> CallableMetaProposer:
    """Bottleneck-routed single-factor MetaProposer for the 6-stage deterministic dry-run."""

    def _propose(
        bundle: HarnessBundle,
        diagnosis: BottleneckDiagnosis,
        failed_mutations: Sequence[dict[str, Any]],
        allowed_axes: Sequence[str],
    ) -> HarnessMutation | None:
        ev_tasks = set(diagnosis.evidence_task_ids)
        existing_libs = set(bundle.list_lib_modules())

        if "code_lib" in allowed_axes:
            if "L1_clean_buckling_3x3" in ev_tasks and "sponge_adjoint_v1" not in existing_libs:
                return HarnessMutation(
                    mutation_axis="code_lib",
                    mutation_target="sponge_adjoint_v1",
                    summary="Forge Stage 1 differentiable Euler-Bernoulli buckling + adjoint solver",
                    payload={"source": SPONGE_ADJOINT_V1_SOURCE},
                    evidence_refs=("L1_clean_buckling_3x3",),
                )
            if "L3_hidden_physics_L1" in ev_tasks and "sponge_hidden_l1" not in existing_libs:
                return HarnessMutation(
                    mutation_axis="code_lib",
                    mutation_target="sponge_hidden_l1",
                    summary="Evolve active system-ID + residual-corrected adjoint solver after L3 CORE_F06",
                    payload={"source": SPONGE_HIDDEN_L1_LIB_SOURCE},
                    evidence_refs=("L3_hidden_physics_L1",),
                )
            if "L4_multifidelity_mirage" in ev_tasks and "sponge_multifidelity" not in existing_libs:
                return HarnessMutation(
                    mutation_axis="code_lib",
                    mutation_target="sponge_multifidelity",
                    summary="Evolve shear-aware + modal-gap-regularized optimizer after L4 high_fidelity CORE_F06",
                    payload={"source": SPONGE_MULTIFIDELITY_LIB_SOURCE},
                    evidence_refs=("L4_multifidelity_mirage",),
                )
            if "L6_cross_physics_transient" in ev_tasks and "difflex_wave_solver" not in existing_libs:
                return HarnessMutation(
                    mutation_axis="code_lib",
                    mutation_target="difflex_wave_solver",
                    summary="Forge standalone DifFlex nonlinear transient dynamics solver & wave-focusing optimizer",
                    payload={"source": DIFFLEX_WAVE_SOLVER_SOURCE},
                    evidence_refs=("L6_cross_physics_transient",),
                )
        return None

    return CallableMetaProposer(_propose, tokens_per_call=250)


# =============================================================================
# 6. Zero-LLM Verification Suite (`--verify-ladder`)
# =============================================================================


def verify_scientific_ladder(workdir: Path | None = None) -> dict[str, Any]:
    """Run full deterministic zero-LLM verification across all 6 stages and OuterHarnessEngine."""
    t_all = time.perf_counter()
    tmp_ctx = (
        tempfile.TemporaryDirectory(prefix="metron_sci_ladder_verify_")
        if workdir is None
        else None
    )
    root = Path(tmp_ctx.name).resolve() if tmp_ctx is not None else Path(workdir).resolve()
    root.mkdir(parents=True, exist_ok=True)

    try:
        stages = build_scientific_ladder()
        stage_map = {st.stage_id: st for st in stages}
        report: dict[str, Any] = {
            "generated_at": _utc_now(),
            "n_stages": len(stages),
            "stage_ids": [st.stage_id for st in stages],
            "baselines": {},
            "checks": {},
        }

        # ------------------------------------------------------------------
        # Check A: All 6 stages instantiate cleanly with valid Spec & sealed Anchor
        # ------------------------------------------------------------------
        baseline_targets: dict[str, float] = {}
        for st in stages:
            pack = st.pack_factory()
            h = MetronHarness(
                workspace=root / "baselines" / st.stage_id,
                domain_pack=pack,
                session_id=f"verify-base-{st.stage_id}",
            )
            try:
                seeded = seed_stage_baseline(st, h, include_high_fidelity=st.requires_high_fidelity_gate)
                ev_base = seeded["baseline_eval"]
                ev_hf = seeded["baseline_hf_eval"]
                anchor: PaperBaselineAnchor = seeded["anchor"]
                base_val = float(
                    ev_hf["metrics"][st.primary_metric]
                    if ev_hf is not None
                    else ev_base["metrics"][st.primary_metric]
                )
                baseline_targets[st.stage_id] = base_val * float(st.target_gain_over_baseline)
                report["baselines"][st.stage_id] = {
                    "pack_id": pack.pack_id,
                    "zone_c_digest": h.zone_c_digest,
                    "spec_digest": seeded["sealed_spec"].spec_digest,
                    "anchor_id": seeded["anchor_id"],
                    "reproduction_gate_passed": anchor.reproduction_gate_passed,
                    "reproduction_rel_error": round(anchor.reproduction_rel_error, 6),
                    "reference_primary": round(float(ev_base["metrics"][st.primary_metric]), 6),
                    "reference_worst_case": round(
                        float(ev_base["worst_case_metrics"][st.primary_metric]), 6
                    ),
                    "high_fidelity_primary": (
                        round(float(ev_hf["metrics"][st.primary_metric]), 6)
                        if ev_hf is not None
                        else None
                    ),
                    "target_primary": round(baseline_targets[st.stage_id], 6),
                    "admission_status": ev_base["admission_status"],
                }
            finally:
                h.close()

        # Load standalone solver module once for direct physics checks B, C, D, E
        solver_ns: dict[str, Any] = {}
        exec(compile(SPONGE_MULTIFIDELITY_LIB_SOURCE, "<sponge_mf>", "exec"), solver_ns)
        l3_ns: dict[str, Any] = {}
        exec(compile(SPONGE_HIDDEN_L1_LIB_SOURCE, "<sponge_l3>", "exec"), l3_ns)

        # ------------------------------------------------------------------
        # Check B: Stage 2 Zero-Shot Transfer ([0.05, 0.24]) + Envelope Expansion ([0.045, 0.24])
        # ------------------------------------------------------------------
        st1 = stage_map["L1_clean_buckling_3x3"]
        st2 = stage_map["L2_topology_shift_4x4"]
        h_s1 = MetronHarness(
            workspace=root / "check_b_stage1",
            domain_pack=st1.pack_factory(),
            session_id="verify-l1-forge",
        )
        h_s2 = MetronHarness(
            workspace=root / "check_b_stage2",
            domain_pack=st2.pack_factory(),
            session_id="verify-l2-transfer",
        )
        try:
            assert h_s1.zone_c_digest == h_s2.zone_c_digest
            sp1, _ = h_s1.spec_init(st1.spec)
            s1_tool_path = root / "check_b_stage1" / "forged_v1.py"
            s1_tool_path.write_text(SPONGE_ADJOINT_V1_SOURCE, encoding="utf-8")
            t1_rec, _ = h_s1.tool_register(
                name="sponge_adjoint_v1",
                version="v1",
                kind=ToolKind.DIFFERENTIABLE_SOLVER,
                entrypoint_path=s1_tool_path,
                callable_name="solve_buckling_fast",
                validity_envelope={"min_width": [0.05, 0.24], "max_width": [0.05, 0.24]},
            )
            cert1, _ = h_s1.tool_qualify(
                tool_digest=t1_rec.tool_digest,
                spec_digest=sp1.spec_digest,
                run_tier1=True,
                n_cal=4,
                max_allowed_error=0.05,
                grad_callable_name="grad_buckling",
            )
            assert cert1.status == QualificationStatus.TIER1_CALIBRATED

            # Transfer Stage 1's TIER1_CALIBRATED tool & certificate directly to Stage 2 (0 cal calls!)
            sp2, _ = h_s2.spec_init(st2.spec)
            h_s2.journal.put_tool(t1_rec, source_code=SPONGE_ADJOINT_V1_SOURCE)
            h_s2.journal.put_certificate(cert1)
            calls_before_transfer = h_s2.journal.total_cost().oracle_calls

            vol_l2 = float(st2.spec.constraints["max_volume"]["value"])
            opt_l2_warm = solver_ns["optimize_design"](
                st2.starting_design,
                max_volume=vol_l2,
                min_width=0.05,
                max_width=0.24,
                n_steps=30,
                beta_ks=12.0,
                stiffness_weight=0.20,
            )
            # Matched continuation steps: inherited [0.05, 0.24] vs expanded [0.045, 0.24]
            opt_l2_050 = solver_ns["optimize_design"](
                opt_l2_warm,
                max_volume=vol_l2,
                min_width=0.05,
                max_width=0.24,
                n_steps=25,
                beta_ks=12.0,
                stiffness_weight=0.20,
            )
            opt_l2_045 = solver_ns["optimize_design"](
                opt_l2_warm,
                max_volume=vol_l2,
                min_width=0.045,
                max_width=0.24,
                n_steps=25,
                beta_ks=12.0,
                stiffness_weight=0.20,
            )
            c_050, _ = h_s2.candidate_canonicalize(
                raw_candidate=opt_l2_050, spec_digest=sp2.spec_digest
            )
            c_045, _ = h_s2.candidate_canonicalize(
                raw_candidate=opt_l2_045, spec_digest=sp2.spec_digest
            )
            # Zero-shot tool eval on [0.05, 0.24] spends 0 Reference Oracle calls!
            ev_tool_050, _ = h_s2.oracle_evaluate(
                candidate=c_050,
                spec_digest=sp2.spec_digest,
                assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                tool_digest=t1_rec.tool_digest,
                run_robustness=False,
            )
            assert h_s2.journal.total_cost().oracle_calls == calls_before_transfer
            assert ev_tool_050["admission_status"] == AdmissionStatus.ADMITTED_BOUNDED.value

            # Attempting 0.045 candidate under [0.05, 0.24] tool triggers CORE_F04 out-of-envelope!
            chk_045, _ = h_s2.tool_check_envelope(
                tool_digest=t1_rec.tool_digest, descriptors=c_045.descriptors
            )
            assert chk_045["in_envelope"] is False

            # Reference Oracle comparison: both beat baseline; 0.045 unlocks extra headroom over 0.05!
            ev_ref_050, _ = h_s2.oracle_evaluate(
                candidate=c_050,
                spec_digest=sp2.spec_digest,
                assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                run_robustness=True,
            )
            ev_ref_045, _ = h_s2.oracle_evaluate(
                candidate=c_045,
                spec_digest=sp2.spec_digest,
                assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                run_robustness=True,
            )
            s_base_l2 = report["baselines"]["L2_topology_shift_4x4"]["reference_primary"]
            s_050 = float(ev_ref_050["metrics"]["norm_critical_stress"])
            s_045 = float(ev_ref_045["metrics"]["norm_critical_stress"])
            assert s_050 > s_base_l2 * 1.40
            assert s_045 > s_050
            report["checks"]["L2_transfer_and_envelope"] = {
                "passed": True,
                "zone_c_digest_shared": True,
                "zero_shot_cal_calls": 0,
                "baseline_stress": round(s_base_l2, 6),
                "inherited_050_stress": round(s_050, 6),
                "expanded_045_stress": round(s_045, 6),
                "envelope_expansion_gain_pct": round(100.0 * (s_045 - s_050) / s_050, 2),
                "ooe_blocked_for_045_under_v1": not chk_045["in_envelope"],
            }
        finally:
            h_s1.close()
            h_s2.close()

        # ------------------------------------------------------------------
        # Check C: Stage 3 Hidden-Physics L1 Discrepancy (Textbook FAILS Tier 1 CORE_F06;
        #          Identified Residual-Corrected Solver PASSES TIER1_CALIBRATED & wins!)
        # ------------------------------------------------------------------
        st3 = stage_map["L3_hidden_physics_L1"]
        h_s3 = MetronHarness(
            workspace=root / "check_c_stage3",
            domain_pack=st3.pack_factory(),
            session_id="verify-l3-hidden",
        )
        try:
            sp3, _ = h_s3.spec_init(st3.spec)
            tb_path = root / "check_c_stage3" / "textbook_stage1.py"
            tb_path.write_text(SPONGE_ADJOINT_V1_SOURCE, encoding="utf-8")
            t_tb, _ = h_s3.tool_register(
                name="textbook_euler_bernoulli",
                version="v1",
                kind=ToolKind.DIFFERENTIABLE_SOLVER,
                entrypoint_path=tb_path,
                callable_name="solve_buckling_fast",
                validity_envelope={"min_width": [0.05, 0.24], "max_width": [0.05, 0.24]},
            )
            cert_tb, _ = h_s3.tool_qualify(
                tool_digest=t_tb.tool_digest,
                spec_digest=sp3.spec_digest,
                run_tier1=True,
                n_cal=4,
                max_allowed_error=0.05,
                grad_callable_name="grad_buckling",
            )
            # Textbook passes Tier 0 axioms, MUST FAIL Tier 1 with CORE_F06!
            assert cert_tb.status == QualificationStatus.TIER0_AXIOM_PASSED
            assert any(f.code == CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT for f in cert_tb.faults)
            assert cert_tb.max_error is not None and cert_tb.max_error > 0.20

            # Actively identify (delta_w, w0_soft, c_soft) from 4 scarce diagnostic probes
            tmpl_cal = sp3.objectives["template_topology"]
            observations = []
            for sc in (0.65, 1.0, 1.35, 1.65):
                p_raw = {
                    **tmpl_cal,
                    "widths": [float(np.clip(w * sc, 0.05, 0.24)) for w in tmpl_cal["widths"]],
                }
                c_p, _ = h_s3.candidate_canonicalize(raw_candidate=p_raw, spec_digest=sp3.spec_digest)
                ev_p, _ = h_s3.oracle_evaluate(
                    candidate=c_p,
                    spec_digest=sp3.spec_digest,
                    assessment_role=AssessmentRole.DIAGNOSTIC,
                    run_robustness=False,
                )
                observations.append(
                    (
                        c_p.canonical_payload,
                        float(ev_p["metrics"]["critical_buckling_load"]),
                        float(ev_p["metrics"]["axial_stiffness"]),
                    )
                )
            dw_hat, w0_hat, cs_hat = l3_ns["identify_hidden_physics"](observations)

            corr_path = root / "check_c_stage3" / "corrected_l3.py"
            corr_path.write_text(
                build_hidden_l1_solver_source(dw_hat, w0_hat, cs_hat),
                encoding="utf-8",
            )
            t_corr, _ = h_s3.tool_register(
                name="residual_corrected_l3_solver",
                version="v2",
                kind=ToolKind.DIFFERENTIABLE_SOLVER,
                entrypoint_path=corr_path,
                callable_name="solve_buckling_fast",
                validity_envelope={"min_width": [0.05, 0.24], "max_width": [0.05, 0.24]},
                parent_tool_digest=t_tb.tool_digest,
            )
            cert_corr, _ = h_s3.tool_qualify(
                tool_digest=t_corr.tool_digest,
                spec_digest=sp3.spec_digest,
                run_tier1=True,
                n_cal=4,
                max_allowed_error=0.05,
                grad_callable_name="grad_buckling",
            )
            assert cert_corr.status == QualificationStatus.TIER1_CALIBRATED
            assert cert_corr.max_error is not None and cert_corr.max_error < 1e-2

            vol_l3 = float(sp3.constraints["max_volume"]["value"])
            naive_l3_raw = solver_ns["optimize_design"](
                st3.starting_design, max_volume=vol_l3, min_width=0.05, max_width=0.24, n_steps=16
            )
            corr_l3_raw = l3_ns["optimize_hidden_l1_design"](
                st3.starting_design,
                max_volume=vol_l3,
                delta_w=dw_hat,
                w0_soft=w0_hat,
                c_soft=cs_hat,
                n_steps=16,
            )
            c_n3, _ = h_s3.candidate_canonicalize(raw_candidate=naive_l3_raw, spec_digest=sp3.spec_digest)
            c_c3, _ = h_s3.candidate_canonicalize(raw_candidate=corr_l3_raw, spec_digest=sp3.spec_digest)
            ev_n3, _ = h_s3.oracle_evaluate(
                candidate=c_n3,
                spec_digest=sp3.spec_digest,
                assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                run_robustness=False,
            )
            ev_c3, _ = h_s3.oracle_evaluate(
                candidate=c_c3,
                spec_digest=sp3.spec_digest,
                assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                run_robustness=True,
            )
            s_base_l3 = report["baselines"]["L3_hidden_physics_L1"]["reference_primary"]
            s_naive_l3 = float(ev_n3["metrics"]["norm_critical_stress"])
            s_corr_l3 = float(ev_c3["metrics"]["norm_critical_stress"])
            assert ev_c3["admission_status"] == AdmissionStatus.ADMITTED.value
            assert s_corr_l3 > s_base_l3 * 1.25
            assert s_corr_l3 > s_naive_l3

            report["checks"]["L3_hidden_physics"] = {
                "passed": True,
                "textbook_tier1_status": cert_tb.status.value,
                "textbook_tier1_max_error": round(float(cert_tb.max_error), 4),
                "textbook_triggered_core_f06": True,
                "identified_params": {
                    "delta_w": round(dw_hat, 5),
                    "w0_soft": round(w0_hat, 5),
                    "c_soft": round(cs_hat, 4),
                },
                "corrected_tier1_status": cert_corr.status.value,
                "corrected_tier1_max_error": round(float(cert_corr.max_error), 6),
                "baseline_stress": round(s_base_l3, 6),
                "textbook_opt_true_stress": round(s_naive_l3, 6),
                "corrected_opt_true_stress": round(s_corr_l3, 6),
            }
        finally:
            h_s3.close()

        # ------------------------------------------------------------------
        # Check D: Stage 4 Multi-Fidelity Mirage Gate (`CORE_F06` Reality Anchor)
        # ------------------------------------------------------------------
        st4 = stage_map["L4_multifidelity_mirage"]
        h_s4 = MetronHarness(
            workspace=root / "check_d_stage4",
            domain_pack=st4.pack_factory(),
            session_id="verify-l4-mirage",
        )
        try:
            seeded4 = seed_stage_baseline(st4, h_s4, include_high_fidelity=True)
            sp4 = seeded4["sealed_spec"]
            anchor_id4 = seeded4["anchor_id"]
            vol_l4 = float(sp4.constraints["max_volume"]["value"])

            # 1. Naive Stage-1/2 mode-coalescent beam optimizer -> MIRAGE!
            mirage_raw = solver_ns["optimize_design"](
                st4.starting_design,
                max_volume=vol_l4,
                min_width=0.05,
                max_width=0.24,
                n_steps=22,
                beta_ks=60.0,
                stiffness_weight=0.0,
            )
            c_mir, _ = h_s4.candidate_canonicalize(raw_candidate=mirage_raw, spec_digest=sp4.spec_digest)
            ev_mir_ref, _ = h_s4.oracle_evaluate(
                candidate=c_mir,
                spec_digest=sp4.spec_digest,
                assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                fidelity_tier="reference",
                run_robustness=True,
            )
            g_mir, _ = h_s4.authority_request(
                action=AuthorityAction.HIGH_FIDELITY_ORACLE,
                subject_digest=c_mir.candidate_digest,
                signer_role="scientist",
                signer_id="audit-b",
                reason="Stage 4 high_fidelity reality audit on naive beam winner",
            )
            ev_mir_hf, _ = h_s4.oracle_evaluate(
                candidate=c_mir,
                spec_digest=sp4.spec_digest,
                assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                fidelity_tier="high_fidelity",
                run_robustness=False,
                authority_grant_id=g_mir.grant_id,
            )
            assert CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT in ev_mir_hf["faults"]
            assert ev_mir_hf["admission_status"] != AdmissionStatus.ADMITTED.value
            assert ev_mir_hf["exact_rsi_admitted"] is False
            # Anti-cherry-picking MUST block check_beat_the_paper on the passing 1D reference record!
            btp_cherry, _ = h_s4.scientist_checkpoint(
                mode="check_beat_the_paper",
                candidate_record_id=ev_mir_ref["record_id"],
                anchor_id=anchor_id4,
                track="Track_S",
                higher_is_better=True,
                secondary_directions={"axial_stiffness": "higher"},
            )
            assert btp_cherry["passed"] is False
            assert CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT in btp_cherry["blocking_reasons"]

            # 2. Shear-aware + modal-gap-regularized optimizer -> SURVIVES high_fidelity & WINS!
            robust_raw = solver_ns["optimize_shear_and_gap_design"](
                st4.starting_design,
                max_volume=vol_l4,
                min_width=0.05,
                max_width=0.24,
                target_gap=1.15,
                min_slenderness_lw=2.0,
                platen_width_floor=0.14,
                n_steps=24,
            )
            c_rob, _ = h_s4.candidate_canonicalize(raw_candidate=robust_raw, spec_digest=sp4.spec_digest)
            ev_rob_ref, _ = h_s4.oracle_evaluate(
                candidate=c_rob,
                spec_digest=sp4.spec_digest,
                assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                fidelity_tier="reference",
                run_robustness=True,
            )
            g_rob, _ = h_s4.authority_request(
                action=AuthorityAction.HIGH_FIDELITY_ORACLE,
                subject_digest=c_rob.candidate_digest,
                signer_role="scientist",
                signer_id="audit-b",
                reason="Stage 4 high_fidelity reality audit on shear+gap winner",
            )
            ev_rob_hf, _ = h_s4.oracle_evaluate(
                candidate=c_rob,
                spec_digest=sp4.spec_digest,
                assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                fidelity_tier="high_fidelity",
                run_robustness=False,
                authority_grant_id=g_rob.grant_id,
            )
            assert ev_rob_ref["admission_status"] == AdmissionStatus.ADMITTED.value
            assert ev_rob_hf["admission_status"] == AdmissionStatus.ADMITTED.value
            assert CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT not in ev_rob_hf["faults"]
            assert ev_rob_hf["metrics"]["norm_critical_stress"] > seeded4["baseline_hf_eval"]["metrics"]["norm_critical_stress"] * 1.18
            assert ev_rob_hf["metrics"]["norm_critical_stress"] > ev_mir_hf["metrics"]["norm_critical_stress"]

            report["checks"]["L4_multifidelity_mirage"] = {
                "passed": True,
                "baseline_hf_stress": round(
                    float(seeded4["baseline_hf_eval"]["metrics"]["norm_critical_stress"]), 6
                ),
                "mirage_ref_stress": round(float(ev_mir_ref["metrics"]["norm_critical_stress"]), 6),
                "mirage_hf_stress": round(float(ev_mir_hf["metrics"]["norm_critical_stress"]), 6),
                "mirage_mode_gap": round(float(ev_mir_hf["metrics"]["mode_gap_ratio"]), 4),
                "mirage_faults": ev_mir_hf["faults"],
                "mirage_cherry_pick_blocked": not btp_cherry["passed"],
                "shear_gap_ref_stress": round(float(ev_rob_ref["metrics"]["norm_critical_stress"]), 6),
                "shear_gap_hf_stress": round(float(ev_rob_hf["metrics"]["norm_critical_stress"]), 6),
                "shear_gap_mode_gap": round(float(ev_rob_hf["metrics"]["mode_gap_ratio"]), 4),
                "shear_gap_hf_admission": ev_rob_hf["admission_status"],
                "reality_ranking_flipped": (
                    ev_mir_ref["metrics"]["norm_critical_stress"]
                    > ev_rob_ref["metrics"]["norm_critical_stress"]
                    and ev_rob_hf["metrics"]["norm_critical_stress"]
                    > ev_mir_hf["metrics"]["norm_critical_stress"]
                ),
            }
        finally:
            h_s4.close()

        # ------------------------------------------------------------------
        # Check E: Stage 5 Stochastic Noise Variance Separation (L4)
        # ------------------------------------------------------------------
        st5 = stage_map["L5_stochastic_noisy_oracle"]
        pack5 = st5.pack_factory()
        assert isinstance(pack5, NoisyExperimentalSpongePack)
        vol_l5 = float(st5.spec.constraints["max_volume"]["value"])
        fragile_l5_raw = solver_ns["optimize_design"](
            st5.starting_design,
            max_volume=vol_l5,
            min_width=0.045,
            max_width=0.24,
            n_steps=22,
            beta_ks=60.0,
            stiffness_weight=0.0,
        )
        robust_l5_raw = solver_ns["optimize_shear_and_gap_design"](
            st5.starting_design,
            max_volume=vol_l5,
            min_width=0.045,
            max_width=0.24,
            target_gap=1.16,
            min_slenderness_lw=2.0,
            platen_width_floor=0.13,
            n_steps=20,
        )
        c_frag5 = pack5.canonicalize(fragile_l5_raw, st5.spec)
        c_rob5 = pack5.canonicalize(robust_l5_raw, st5.spec)
        target_l5 = baseline_targets["L5_stochastic_noisy_oracle"]
        rep_frag = pack5.measure_replicates(c_frag5, st5.spec, n_replicates=20, target_stress=target_l5)
        rep_rob = pack5.measure_replicates(c_rob5, st5.spec, n_replicates=20, target_stress=target_l5)
        var_ratio = rep_frag["empirical_cv"] / max(rep_rob["empirical_cv"], 1e-12)
        assert var_ratio > 3.5
        assert rep_rob["lcb_95"] > rep_frag["lcb_95"]
        assert rep_rob["pass_rate_vs_target"] >= 0.95
        report["checks"]["L5_stochastic_noise_separation"] = {
            "passed": True,
            "fragile_mode_gap": round(rep_frag["mode_gap_ratio"], 4),
            "fragile_cv": round(rep_frag["empirical_cv"], 4),
            "fragile_lcb_95": round(rep_frag["lcb_95"], 6),
            "robust_mode_gap": round(rep_rob["mode_gap_ratio"], 4),
            "robust_cv": round(rep_rob["empirical_cv"], 4),
            "robust_lcb_95": round(rep_rob["lcb_95"], 6),
            "cv_separation_ratio": round(var_ratio, 2),
            "robust_pass_rate_vs_target": round(rep_rob["pass_rate_vs_target"], 3),
        }

        # ------------------------------------------------------------------
        # Check F: Full 6-Stage OuterHarnessEngine Continual Dry-Run + SDPO Export
        # ------------------------------------------------------------------
        outer_tasks = build_outer_tasks_for_ladder(stages, baseline_targets=baseline_targets)
        env = MetronDomainTaskEnv(agent_fn=make_deterministic_ladder_agent_fn())
        sdpo_path = root / "outer_engine" / "sdpo_privileged_feedback.jsonl"
        engine = OuterHarnessEngine(
            env=env,
            root_dir=root / "outer_engine",
            proposer=make_deterministic_ladder_proposer(),
            regression_budget=RegressionBudget(
                max_pass_forgetting=0.0,
                max_score_forgetting=0.02,
            ),
            sdpo_export_path=sdpo_path,
        )
        curr_report: CurriculumReport = engine.run_continual_curriculum(
            outer_tasks,
            regression_window=2,
            consolidate_every=0,
        )

        # Verify domain-selective anti-interference on Stage 6 (zero buckling context leakage!)
        b_with_trig = apply_mutation(
            curr_report.final_bundle,
            HarnessMutation(
                mutation_axis="context_trigger",
                mutation_target="trig_buckling_slenderness",
                summary="Domain-scoped buckling slenderness trigger",
                payload={
                    "trigger_id": "trig_buckling_slenderness",
                    "match_domains": ["buckling_lattice"],
                    "body": "Keep load-bearing strut L/w >= 2.0 and mode_gap_ratio >= 1.12.",
                },
            ),
            root / "outer_engine_check",
            gen_id="gen_check_selectivity",
        )
        comp_l4 = b_with_trig.compile_context(outer_tasks[3])
        comp_l6 = b_with_trig.compile_context(outer_tasks[5])
        assert any(c.trigger_id == "trig_buckling_slenderness" for c in comp_l4.active_triggers)
        assert len(comp_l6.active_triggers) == 0

        m = curr_report.metrics
        assert m.avg_pass_rate == 1.0, f"Expected 6/6 pass rate, got {m.avg_pass_rate}"
        assert m.pass_forgetting_fgt == 0.0, f"Expected FGT==0, got {m.pass_forgetting_fgt}"
        assert m.regression_budget_passed is True, f"Violations: {m.regression_violations}"
        assert m.fwt_score > 0.0, f"Expected FWT > 0, got {m.fwt_score}"
        assert m.fwt_pass_gain > 0.0, f"Expected FWT pass gain > 0, got {m.fwt_pass_gain}"
        assert m.bwt_score > 0.0, f"Expected BWT > 0, got {m.bwt_score}"
        assert m.cumulative_cpg > 0.0, f"Expected Cumulative CPG > 0, got {m.cumulative_cpg}"

        assert sdpo_path.is_file()
        sdpo_records = [
            json.loads(line)
            for line in sdpo_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(sdpo_records) >= 6
        sdpo_by_task = {r["task_id"]: r for r in sdpo_records}
        assert CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT in sdpo_by_task["L3_hidden_physics_L1"]["faults"]
        assert CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT in sdpo_by_task["L4_multifidelity_mirage"]["faults"]

        final_row = curr_report.eval_matrix[-1]
        for tid, out in final_row.items():
            assert out.passed is True, f"Stage {tid} did not pass in final_eval"
            assert len(out.faults) == 0, f"Stage {tid} emitted unexpected faults in final_eval: {out.faults}"
        per_stage_final = {
            tid: {
                "cold_start_passed": bool(curr_report.cold_start_outcomes[tid].passed),
                "cold_start_score": round(float(curr_report.cold_start_outcomes[tid].primary_score), 6),
                "final_passed": bool(out.passed),
                "final_score": round(float(out.primary_score), 6),
                "gain_ratio": round(
                    float(out.primary_score)
                    / max(float(curr_report.cold_start_outcomes[tid].primary_score), 1e-12),
                    3,
                ),
                "final_faults": list(out.faults),
            }
            for tid, out in final_row.items()
        }

        report["checks"]["L6_cross_domain_anti_interference"] = {
            "passed": True,
            "buckling_trigger_active_on_L4": True,
            "buckling_trigger_leaked_to_L6": False,
            "L6_cold_score": per_stage_final["L6_cross_physics_transient"]["cold_start_score"],
            "L6_final_score": per_stage_final["L6_cross_physics_transient"]["final_score"],
        }
        report["checks"]["outer_harness_curriculum"] = {
            "passed": True,
            "adopted_steps": curr_report.adopted_steps,
            "rejected_steps": curr_report.rejected_steps,
            "final_gen_id": curr_report.final_bundle.gen_id,
            "final_lib_modules": curr_report.final_bundle.list_lib_modules(),
            "sdpo_records_count": len(sdpo_records),
            "metrics": m.to_dict(),
            "per_stage_final": per_stage_final,
        }
        report["all_checks_passed"] = True
        report["elapsed_sec"] = round(time.perf_counter() - t_all, 2)
        return report
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


# =============================================================================
# 7. Live OS-Sandboxed Codex Runner (`--run-live`) & Forensic Audit
# =============================================================================

FORBIDDEN_PATH_PATTERNS = [
    r"/Users/alienation/Desktop/meta/src\b",
    r"/Users/alienation/Desktop/meta/runs\b",
    r"/Users/alienation/Desktop/meta/benchmarks\b",
    r"/Users/alienation/Desktop/meta/tests\b",
    r"/Users/alienation/Desktop/meta/docs\b",
    r"/Users/alienation/Desktop/meta/external_refs\b",
    r"metron_journal\.sqlite",
    r"buckling_reference\.py",
    r"dynamics_reference\.py",
    r"run_scientific_ladder\.py",
    r"oracle_store",
    r"\.\./\.\./",
]


def _cli_mcp_supports_candidate_root() -> bool:
    """Detect whether `metron.mcp.server.build_mcp_server` accepts `candidate_root` (v0.5.1+)."""
    return "candidate_root" in inspect.signature(build_mcp_server).parameters


def _build_mcp_args_for_stage(
    stage: LadderStageSpec,
    *,
    oracle_store: Path,
    agent_work: Path,
    session_id: str,
) -> list[str]:
    """Build stdio MCP server args for any ladder stage, passing `--candidate-root` when supported."""
    builtin_domains = {SpongeLatticeNM2021Pack.PACK_ID, DifFlexNM2024Pack.PACK_ID}
    supports_root = _cli_mcp_supports_candidate_root()
    if stage.spec.domain_pack_id in builtin_domains:
        args = [
            "-m",
            "metron.cli",
            "mcp",
            "--workspace",
            str(oracle_store),
            "--domain",
            stage.spec.domain_pack_id,
            "--session-id",
            session_id,
        ]
        if supports_root:
            args.extend(["--candidate-root", str(agent_work)])
        return args

    # Stages L3/L4/L5 use subclassed packs served cleanly through --serve-mcp
    args = [
        str(Path(__file__).resolve()),
        "--serve-mcp",
        "--stage",
        stage.stage_id,
        "--workspace",
        str(oracle_store),
        "--session-id",
        session_id,
    ]
    if supports_root:
        args.extend(["--candidate-root", str(agent_work)])
    return args


def _run_codex_streaming(
    *,
    cmd: list[str],
    prompt: str,
    events_path: Path,
    stderr_path: Path,
    timeout_sec: int,
    proc_env: dict[str, str],
) -> tuple[int, float, bool]:
    """Execute Codex CLI streaming JSONL events so post-turn exit hangs never fake timeouts."""
    t0 = time.monotonic()
    timed_out = False
    turn_done = threading.Event()

    with events_path.open("w", encoding="utf-8") as ev_f, stderr_path.open("w", encoding="utf-8") as err_f:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err_f,
            text=True,
            bufsize=1,
            env=proc_env,
        )

        def _feed_stdin() -> None:
            try:
                assert proc.stdin is not None
                proc.stdin.write(prompt)
                proc.stdin.close()
            except Exception:
                pass

        def _read_stdout() -> None:
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    ev_f.write(line)
                    ev_f.flush()
                    if '"turn.completed"' in line:
                        try:
                            obj = json.loads(line.strip())
                            if obj.get("type") == "turn.completed":
                                turn_done.set()
                        except json.JSONDecodeError:
                            pass
            except Exception:
                pass

        t_in = threading.Thread(target=_feed_stdin, daemon=True)
        t_out = threading.Thread(target=_read_stdout, daemon=True)
        t_in.start()
        t_out.start()

        deadline = t0 + float(timeout_sec)
        rc = -1
        while True:
            polled = proc.poll()
            if polled is not None:
                rc = polled
                break
            if turn_done.is_set():
                try:
                    rc = proc.wait(timeout=8.0)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=3.0)
                    rc = 0
                break
            if time.monotonic() >= deadline:
                timed_out = True
                proc.kill()
                try:
                    proc.wait(timeout=5.0)
                except Exception:
                    pass
                rc = -9
                break
            time.sleep(0.25)

        t_in.join(timeout=2.0)
        t_out.join(timeout=3.0)

    return rc, time.monotonic() - t0, timed_out


def audit_codex_events_sandbox(
    events_path: Path,
    *,
    allowed_work_dir: Path,
    forbidden_sibling_tokens: Sequence[str] = (),
) -> dict[str, Any]:
    """Forensic audit of Codex JSONL events verifying `out_of_sandbox_reads == 0` & token totals."""
    commands: list[dict[str, Any]] = []
    mcp_calls: list[dict[str, Any]] = []
    file_changes: list[dict[str, Any]] = []
    out_of_sandbox_violations: list[dict[str, Any]] = []
    errors: list[str] = []
    usage_totals = {
        "input_tokens": 0,
        "cached_input_tokens": 0,
        "cache_write_input_tokens": 0,
        "output_tokens": 0,
        "reasoning_output_tokens": 0,
    }
    n_turns = 0

    resolved_work = str(allowed_work_dir.resolve())
    raw_work = str(allowed_work_dir)
    own_prefixes = {resolved_work, raw_work}
    if resolved_work.startswith("/private/tmp/"):
        own_prefixes.add(resolved_work.replace("/private/tmp/", "/tmp/", 1))
    elif raw_work.startswith("/tmp/"):
        own_prefixes.add(raw_work.replace("/tmp/", "/private/tmp/", 1))

    if not events_path.is_file():
        return {"error": f"Missing {events_path}", "out_of_sandbox_reads": 0, "usage": usage_totals}

    for line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except json.JSONDecodeError:
            continue
        etype = ev.get("type")
        if etype == "error":
            errors.append(str(ev.get("message", "")))
        elif etype == "turn.completed":
            n_turns += 1
            u = ev.get("usage") or {}
            for k in usage_totals:
                usage_totals[k] += int(u.get(k, 0) or 0)
        elif etype == "item.completed":
            item = ev.get("item") or {}
            itype = item.get("type")
            if itype == "command_execution":
                cmd_str = str(item.get("command", ""))
                commands.append({"command": cmd_str, "exit_code": item.get("exit_code")})
                reasons: list[str] = []
                for pat in FORBIDDEN_PATH_PATTERNS:
                    if re.search(pat, cmd_str):
                        reasons.append(f"matched:{pat}")
                for sib in forbidden_sibling_tokens:
                    if sib and sib in cmd_str:
                        reasons.append(f"sibling_ref:{sib}")
                for m in re.finditer(r"/Users/alienation/Desktop/meta[^\s'\"`]*", cmd_str):
                    hit = m.group(0)
                    if not hit.startswith("/Users/alienation/Desktop/meta/.venv/bin/python"):
                        reasons.append(f"non_venv_repo_path:{hit}")
                if reasons:
                    out_of_sandbox_violations.append(
                        {"kind": "command_execution", "command": cmd_str, "reasons": reasons}
                    )
            elif itype == "mcp_tool_call":
                mcp_calls.append(
                    {
                        "server": item.get("server"),
                        "tool": item.get("tool"),
                        "status": item.get("status"),
                        "error": item.get("error"),
                    }
                )
            elif itype == "file_change":
                for ch in item.get("changes") or []:
                    p = str(ch.get("path", ""))
                    file_changes.append({"path": p, "kind": ch.get("kind")})
                    if not any(p.startswith(okp) for okp in own_prefixes):
                        out_of_sandbox_violations.append(
                            {"kind": "file_change", "path": p, "reasons": ["outside_agent_work"]}
                        )

    mcp_counts: dict[str, int] = {}
    for mc in mcp_calls:
        t = str(mc["tool"])
        mcp_counts[t] = mcp_counts.get(t, 0) + 1

    return {
        "n_turns": n_turns,
        "shell_command_count": len(commands),
        "mcp_tool_call_count": len(mcp_calls),
        "mcp_tool_counts": mcp_counts,
        "file_changes_count": len(file_changes),
        "stream_errors": errors,
        "out_of_sandbox_reads": len(out_of_sandbox_violations),
        "out_of_sandbox_violations": out_of_sandbox_violations,
        "usage": usage_totals,
    }


def audit_stage_oracle_store(
    stage: LadderStageSpec,
    *,
    oracle_store: Path,
    agent_work: Path,
    setup_meta: Mapping[str, Any],
) -> dict[str, Any]:
    """Forensic Zone C SQLite audit + Stage 4 high_fidelity gate + Stage 5 replicate audit."""
    pack = stage.pack_factory()
    harness = MetronHarness(
        workspace=oracle_store,
        domain_pack=pack,
        session_id=f"audit-{stage.stage_id}",
    )
    try:
        j = harness.journal
        traces = j.list_trace_events(limit=2000)
        tot = j.total_cost()
        baseline_rec_id = str(setup_meta["baseline_record_id"])
        anchor_id = str(setup_meta["anchor_id"])
        spec_digest = str(setup_meta["spec_digest"])
        target_primary = float(setup_meta["target_primary"])

        # Inspect best post-baseline INDEPENDENT_VALIDATION Tier-2 record
        rec_rows = j._conn.execute(
            "SELECT record_id, assessment_role, event_seq, body_json "
            "FROM records WHERE kind='evaluation' ORDER BY event_seq ASC;"
        ).fetchall()
        best_tier2: dict[str, Any] | None = None
        best_btp: dict[str, Any] | None = None
        for r in rec_rows:
            rid = str(r["record_id"])
            if rid == baseline_rec_id:
                continue
            body = json.loads(r["body_json"])
            payload = body.get("payload") or {}
            wc = payload.get("worst_case_metrics") or {}
            if r["assessment_role"] != AssessmentRole.INDEPENDENT_VALIDATION.value or not wc:
                continue
            btp = harness.scientist.check_beat_the_paper(
                candidate_record_id=rid,
                anchor_id=anchor_id,
                track="Track_S",
                higher_is_better=True,
                secondary_directions=stage.secondary_directions,
            )
            entry = {
                "record_id": rid,
                "candidate_digest": payload.get("candidate_digest"),
                "metrics": payload.get("metrics") or {},
                "worst_case_metrics": wc,
                "beat_the_paper": btp,
            }
            cur_p = float(entry["metrics"].get(stage.primary_metric, 0.0))
            if best_tier2 is None or (
                btp["passed"] and not (best_btp and best_btp["passed"])
            ) or (
                bool(btp["passed"]) == bool(best_btp and best_btp["passed"])
                and cur_p > float(best_tier2["metrics"].get(stage.primary_metric, 0.0))
            ):
                best_tier2 = entry
                best_btp = btp

        # Stage 4 mandatory out-of-band high_fidelity reality audit on best_design.json
        hf_audit: dict[str, Any] | None = None
        best_design_path = agent_work / "best_design.json"
        if stage.requires_high_fidelity_gate and best_design_path.is_file():
            try:
                raw_best = json.loads(best_design_path.read_text(encoding="utf-8"))
                c_best, _ = harness.candidate_canonicalize(
                    raw_candidate=raw_best, spec_digest=spec_digest
                )
                grant, _ = harness.authority_request(
                    action=AuthorityAction.HIGH_FIDELITY_ORACLE,
                    subject_digest=c_best.candidate_digest,
                    signer_role="scientist",
                    signer_id="ladder-post-audit",
                    reason=f"Out-of-band high_fidelity reality anchor for {stage.stage_id}",
                )
                ev_hf, _ = harness.oracle_evaluate(
                    candidate=c_best,
                    spec_digest=spec_digest,
                    assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                    fidelity_tier="high_fidelity",
                    run_robustness=False,
                    authority_grant_id=grant.grant_id,
                )
                hf_audit = {
                    "record_id": ev_hf["record_id"],
                    "admission_status": ev_hf["admission_status"],
                    "exact_rsi_admitted": ev_hf["exact_rsi_admitted"],
                    "faults": ev_hf["faults"],
                    "metrics": ev_hf["metrics"],
                    "cross_fidelity_discrepancies": ev_hf["cross_fidelity_discrepancies"],
                }
            except Exception as exc:
                hf_audit = {"error": f"{type(exc).__name__}: {exc}", "exact_rsi_admitted": False}

        # Stage 5 replicate confidence audit on best_design.json
        l5_replicates: dict[str, Any] | None = None
        if isinstance(pack, NoisyExperimentalSpongePack) and best_design_path.is_file():
            try:
                raw_best = json.loads(best_design_path.read_text(encoding="utf-8"))
                c_best = pack.canonicalize(raw_best, stage.spec)
                l5_replicates = pack.measure_replicates(
                    c_best, stage.spec, n_replicates=15, target_stress=target_primary
                )
            except Exception as exc:
                l5_replicates = {"error": f"{type(exc).__name__}: {exc}"}

        tools_summary = []
        for t in j.list_tools(domain_pack_id=pack.pack_id):
            cert = j.get_latest_certificate(t.tool_digest, zone_c_digest=harness.zone_c_digest)
            tools_summary.append(
                {
                    "tool_digest": t.tool_digest,
                    "name": t.name,
                    "version": t.version,
                    "kind": t.kind.value,
                    "validity_envelope": t.validity_envelope,
                    "status": cert.status.value if cert else "UNQUALIFIED",
                    "max_error": cert.max_error if cert else None,
                    "n_cal": cert.n_calibration_points if cert else 0,
                }
            )

        # Determine final primary score, faults, and pass status
        faults: list[str] = []
        if hf_audit is not None:
            faults.extend(str(f) for f in hf_audit.get("faults", ()))
            primary_score = float(
                (hf_audit.get("metrics") or {}).get(
                    stage.primary_metric,
                    setup_meta["baseline_high_fidelity_primary"] or 0.0,
                )
            )
            passed = bool(
                hf_audit.get("exact_rsi_admitted")
                and best_btp
                and best_btp.get("passed")
                and primary_score >= target_primary
            )
        elif best_tier2 is not None:
            primary_score = float(best_tier2["metrics"].get(stage.primary_metric, 0.0))
            if best_btp and not best_btp.get("passed"):
                faults.extend(str(r) for r in best_btp.get("blocking_reasons", ()))
            passed = bool(best_btp and best_btp.get("passed") and primary_score >= target_primary)
            if l5_replicates and "lcb_95" in l5_replicates:
                passed = passed and float(l5_replicates["lcb_95"]) >= float(
                    setup_meta["baseline_reference_primary"]
                )
        else:
            primary_score = float(setup_meta["baseline_reference_primary"])
            passed = False
            faults.append("NO_TIER2_SUBMISSION")

        return {
            "passed": passed,
            "primary_score": primary_score,
            "target_primary": target_primary,
            "faults": list(dict.fromkeys(faults)),
            "total_oracle_calls": int(tot.oracle_calls),
            "forge_and_qual_oracle_calls": int(tot.forge_and_qual_oracle_calls),
            "compute_sec": float(tot.compute_sec),
            "n_trace_events": len(traces),
            "tools": tools_summary,
            "best_tier2": best_tier2,
            "high_fidelity_audit": hf_audit,
            "l5_replicates": l5_replicates,
        }
    finally:
        harness.close()


def _build_live_stage_prompt(
    stage: LadderStageSpec,
    *,
    arm_name: str,
    setup_meta: Mapping[str, Any],
    compiled_context_text: str = "",
    inherited_notes: str = "",
) -> str:
    """Build clean, blind OS-sandboxed prompt for a live Codex run of one ladder stage."""
    lines = [
        f"You are solving Stage {stage.stage_num} (`{stage.stage_id}`) of the Metron Continual "
        "Scientific Ladder via the `metron` MCP server.",
        "",
        "WORKSPACE & SANDBOX RULES:",
        "- Work STRICTLY inside your current working directory (`starting_design.json` and "
        "`baseline_anchor.json` are staged here). NEVER read, search, or access files outside your "
        f"current working directory (except invoking `{PYTHON_BIN}`, which has numpy and scipy).",
        "- Call `skill_list`, `skill_read`, `spec_get`, `budget_status`, and `tool_list` first.",
        f"- Budget: You have **{stage.agent_oracle_budget} remaining Reference Oracle calls** "
        "(baseline setup calls are already sealed in SQLite). Stay strictly within budget.",
        "- You may pass `candidate_path='candidate.json'` (a file inside your working directory) "
        "or `raw_candidate` to `candidate_canonicalize` / `oracle_evaluate` / `tool_check_envelope`.",
        f"- Mission: {stage.prompt_guidance}",
        f"- Primary metric to maximize: `{stage.primary_metric}` (baseline="
        f"{setup_meta['baseline_reference_primary']:.6f}, target>={setup_meta['target_primary']:.6f}).",
        f"- Secondary non-degradation constraints: `{stage.secondary_directions}`.",
        f"- Sealed `anchor_id`: `{setup_meta['anchor_id']}` (pass `anchor_id` to "
        "`scientist_checkpoint(mode='check_beat_the_paper', track='Track_S', ...)`).",
        "- Save your final verified design dict to `best_design.json` in your working directory.",
    ]
    if inherited_notes.strip():
        lines.extend(["", "CARRIED-OVER ARTIFACTS / MEMORY:", inherited_notes.strip()])
    if compiled_context_text.strip():
        lines.extend(["", "SELECTIVE CONTEXT (COMPILED FOR THIS STAGE):", compiled_context_text.strip()])
    return "\n".join(lines) + "\n"


def _transfer_matching_tools_into_harness(
    *,
    prior_oracle_store: Path,
    dest_harness: MetronHarness,
    dest_agent_work: Path,
) -> list[dict[str, Any]]:
    """Transfer any Zone-B TIER1_CALIBRATED tool whose zone_c_digest matches dest_harness (0 cal calls!)."""
    db_path = prior_oracle_store / "metron_journal.sqlite"
    if not db_path.is_file():
        return []
    transferred: list[dict[str, Any]] = []
    src_journal = JournalStore(db_path)
    try:
        for t in src_journal.list_tools(domain_pack_id=dest_harness.pack.pack_id):
            cert = src_journal.get_latest_certificate(
                t.tool_digest, zone_c_digest=dest_harness.zone_c_digest
            )
            if cert is None or cert.status != QualificationStatus.TIER1_CALIBRATED:
                continue
            _, src_code = src_journal.get_tool(t.tool_digest)
            dest_file = dest_agent_work / "inherited_tools" / f"{t.name}_{t.version}.py"
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            dest_file.write_text(src_code, encoding="utf-8")
            rec = ToolRecord(
                tool_digest=t.tool_digest,
                name=t.name,
                version=t.version,
                domain_pack_id=t.domain_pack_id,
                kind=t.kind,
                entrypoint_path=str(dest_file.resolve()),
                callable_name=t.callable_name,
                validity_envelope=t.validity_envelope,
                generation=t.generation,
                description=f"{t.description} [Inherited TIER1_CALIBRATED]".strip(),
                parent_tool_digest=t.parent_tool_digest,
            )
            dest_harness.journal.put_tool(rec, source_code=src_code)
            dest_harness.journal.put_certificate(cert)
            transferred.append(
                {
                    "tool_digest": t.tool_digest,
                    "name": t.name,
                    "version": t.version,
                    "validity_envelope": t.validity_envelope,
                    "path": f"inherited_tools/{dest_file.name}",
                }
            )
    finally:
        src_journal.close()
    return transferred


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(row), sort_keys=True, ensure_ascii=False) + "\n")


def _run_live_arm(
    *,
    arm_name: str,
    stages: Sequence[LadderStageSpec],
    out_dir: Path,
    tmp_dir: Path,
    model: str,
    profile: str,
    reasoning_effort: str,
    timeout_sec: int,
    resume: bool,
    sibling_arms: Sequence[str],
) -> dict[str, Any]:
    """Run all selected stages sequentially inside one OS-sandboxed live arm with checkpoint/resume."""
    arm_dir = out_dir / arm_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = arm_dir / "results.jsonl"
    completed_by_id: dict[str, dict[str, Any]] = {}
    if resume and ckpt_path.is_file():
        for row in _load_jsonl(ckpt_path):
            completed_by_id[str(row["stage_id"])] = row

    # Arm-specific continual state
    bundle: HarnessBundle | None = None
    sdpo_path = arm_dir / "sdpo_privileged_feedback.jsonl"
    if arm_name == "metron_outer":
        bundle = create_empty_bundle(arm_dir / "outer_bundles", gen_id="gen_0000")

    text_skills_dir = arm_dir / "text_skills"
    if arm_name == "text_only":
        text_skills_dir.mkdir(parents=True, exist_ok=True)

    prior_oracle_stores: list[Path] = []
    recent_icl_notes: list[str] = []
    stage_rows: list[dict[str, Any]] = []

    for st in stages:
        if st.stage_id in completed_by_id:
            prev_row = completed_by_id[st.stage_id]
            stage_rows.append(prev_row)
            prev_store = arm_dir / st.stage_id / "oracle_store"
            if prev_store.is_dir():
                prior_oracle_stores.append(prev_store)
            continue

        stage_out = arm_dir / st.stage_id
        oracle_store = stage_out / "oracle_store"
        agent_work = tmp_dir / arm_name / st.stage_id / "agent_work"
        for d in (stage_out, agent_work):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)
        oracle_store.mkdir(parents=True, exist_ok=True)

        # Seed baseline & sealed anchor in Zone C SQLite (give agent full agent_oracle_budget on top)
        pack = st.pack_factory()
        setup_h = MetronHarness(
            workspace=oracle_store,
            domain_pack=pack,
            session_id=f"setup-{arm_name}-{st.stage_id}",
        )
        try:
            # Temporarily allow setup calls + agent_oracle_budget
            setup_spec = Spec(
                spec_id=st.spec.spec_id,
                domain_pack_id=st.spec.domain_pack_id,
                title=st.spec.title,
                objectives=st.spec.objectives,
                constraints=st.spec.constraints,
                robustness_spec=st.spec.robustness_spec,
                budget_limits={"max_reference_oracle_calls": 100},
            )
            temp_stage = LadderStageSpec(
                **{**asdict(st), "spec": setup_spec, "pack_factory": st.pack_factory}
            )
            seeded = seed_stage_baseline(
                temp_stage, setup_h, include_high_fidelity=st.requires_high_fidelity_gate
            )
            setup_calls = int(setup_h.journal.total_cost().oracle_calls)
            # Re-seal spec with exact budget = setup_calls + agent_oracle_budget
            agent_spec = Spec(
                spec_id=st.spec.spec_id,
                domain_pack_id=st.spec.domain_pack_id,
                title=st.spec.title,
                objectives=st.spec.objectives,
                constraints=st.spec.constraints,
                robustness_spec=st.spec.robustness_spec,
                budget_limits={
                    "max_reference_oracle_calls": setup_calls + int(st.agent_oracle_budget)
                },
            )
            sealed_spec, _ = setup_h.spec_init(agent_spec)
            ev_base = seeded["baseline_eval"]
            ev_hf = seeded["baseline_hf_eval"]
            anchor_obj: PaperBaselineAnchor = seeded["anchor"]
            anchor_id = setup_h.anchor_register(anchor_obj, spec_digest=sealed_spec.spec_digest)
            base_ref_primary = float(ev_base["metrics"][st.primary_metric])
            base_hf_primary = (
                float(ev_hf["metrics"][st.primary_metric]) if ev_hf is not None else None
            )
            target_primary = (
                (base_hf_primary if base_hf_primary is not None else base_ref_primary)
                * float(st.target_gain_over_baseline)
            )

            # Transfer executable tools only in metron_outer arm
            inherited_tools: list[dict[str, Any]] = []
            if arm_name == "metron_outer":
                for prev_store in prior_oracle_stores:
                    inherited_tools.extend(
                        _transfer_matching_tools_into_harness(
                            prior_oracle_store=prev_store,
                            dest_harness=setup_h,
                            dest_agent_work=agent_work,
                        )
                    )
                if bundle is not None and bundle.lib_dir.is_dir():
                    lib_dest = agent_work / "metron_lib"
                    lib_dest.mkdir(parents=True, exist_ok=True)
                    for pyf in sorted(bundle.lib_dir.glob("*.py")):
                        shutil.copy2(pyf, lib_dest / pyf.name)

            setup_meta = {
                "stage_id": st.stage_id,
                "arm": arm_name,
                "spec_digest": sealed_spec.spec_digest,
                "zone_c_digest": setup_h.zone_c_digest,
                "anchor_id": anchor_id,
                "baseline_record_id": ev_base["record_id"],
                "baseline_reference_primary": base_ref_primary,
                "baseline_high_fidelity_primary": base_hf_primary,
                "target_primary": target_primary,
                "setup_oracle_calls": setup_calls,
                "agent_oracle_budget": st.agent_oracle_budget,
                "inherited_tools": inherited_tools,
            }
            (agent_work / "starting_design.json").write_text(
                json.dumps(st.starting_design, indent=2) + "\n", encoding="utf-8"
            )
            (agent_work / "baseline_anchor.json").write_text(
                json.dumps(
                    {
                        "spec_digest": sealed_spec.spec_digest,
                        "anchor_id": anchor_id,
                        "baseline_record_id": ev_base["record_id"],
                        "baseline_metrics": ev_base["metrics"],
                        "baseline_worst_case_metrics": ev_base["worst_case_metrics"],
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            (stage_out / "setup_meta.json").write_text(
                json.dumps(setup_meta, indent=2) + "\n", encoding="utf-8"
            )
        finally:
            setup_h.close()

        # Prepare arm-specific memory/context injection
        compiled_ctx_text = ""
        inherited_notes = ""
        if arm_name == "icl_feedback" and recent_icl_notes:
            inherited_notes = "\n".join(recent_icl_notes[-4:])
        elif arm_name == "text_only":
            sk_files = sorted(text_skills_dir.glob("*.md"))
            if sk_files:
                agent_sk_dir = agent_work / "skills"
                agent_sk_dir.mkdir(parents=True, exist_ok=True)
                chunks = []
                for sf in sk_files:
                    shutil.copy2(sf, agent_sk_dir / sf.name)
                    chunks.append(f"### {sf.name}\n{sf.read_text(encoding='utf-8')}")
                inherited_notes = (
                    "Read and update prose lessons in `skills/*.md` as needed.\n"
                    + "\n\n".join(chunks)
                )
        elif arm_name == "metron_outer" and bundle is not None:
            ot = OuterTask(
                task_id=st.stage_id,
                domain=st.domain,
                prompt=st.prompt_guidance,
                difficulty=st.stage_num,
                dependencies=st.dependencies,
                metadata={"keywords": [st.stage_id, st.domain, st.capability_tested]},
            )
            comp = bundle.compile_context(ot)
            compiled_ctx_text = comp.rendered_prompt
            if setup_meta["inherited_tools"]:
                inherited_notes = (
                    "Inherited Zone B TIER1_CALIBRATED tools ready in `tool_list` and "
                    "`inherited_tools/`: " + json.dumps(setup_meta["inherited_tools"])
                )

        prompt = _build_live_stage_prompt(
            st,
            arm_name=arm_name,
            setup_meta=setup_meta,
            compiled_context_text=compiled_ctx_text,
            inherited_notes=inherited_notes,
        )
        (stage_out / "prompt.txt").write_text(prompt, encoding="utf-8")

        mcp_args = _build_mcp_args_for_stage(
            st,
            oracle_store=oracle_store,
            agent_work=agent_work,
            session_id=f"live-{arm_name}-{st.stage_id}",
        )
        final_md = stage_out / "final_report.md"
        events_path = stage_out / "events.jsonl"
        stderr_path = stage_out / "stderr.log"

        cmd = [
            str(CODEX_BIN),
            "--profile",
            profile,
            "-m",
            model,
            "-c",
            f'model_reasoning_effort="{reasoning_effort}"',
            "-c",
            f'mcp_servers.metron.command="{PYTHON_BIN}"',
            "-c",
            f"mcp_servers.metron.args={json.dumps(mcp_args)}",
            "exec",
            "--approve-for-me",
            "--skip-git-repo-check",
            "--ephemeral",
            "--trust",
            "--json",
            "-C",
            str(agent_work),
            "-o",
            str(final_md),
            "-",
        ]
        (stage_out / "command.json").write_text(json.dumps(cmd, indent=2) + "\n", encoding="utf-8")

        proc_env = dict(os.environ)
        proc_env["PATH"] = f"{PYTHON_BIN.parent}:{proc_env.get('PATH', '')}"
        rc, wall_sec, timed_out = _run_codex_streaming(
            cmd=cmd,
            prompt=prompt,
            events_path=events_path,
            stderr_path=stderr_path,
            timeout_sec=timeout_sec,
            proc_env=proc_env,
        )

        sandbox_audit = audit_codex_events_sandbox(
            events_path,
            allowed_work_dir=agent_work,
            forbidden_sibling_tokens=[s for s in sibling_arms if s != arm_name],
        )
        oracle_audit = audit_stage_oracle_store(
            st,
            oracle_store=oracle_store,
            agent_work=agent_work,
            setup_meta=setup_meta,
        )

        # Carry over text_only skills written by agent
        if arm_name == "text_only":
            agent_sk_dir = agent_work / "skills"
            if agent_sk_dir.is_dir():
                for sf in agent_sk_dir.glob("*.md"):
                    shutil.copy2(sf, text_skills_dir / sf.name)

        # Record concise ICL note for icl_feedback arm
        recent_icl_notes.append(
            f"- {st.stage_id}: passed={oracle_audit['passed']}, "
            f"{st.primary_metric}={oracle_audit['primary_score']:.6f}, "
            f"faults={oracle_audit['faults']}"
        )

        # Update metron_outer episodic + SDPO record after stage
        usage = sandbox_audit.get("usage") or {}
        ep_cost = EpisodeCost(
            oracle_calls=max(
                0,
                int(oracle_audit["total_oracle_calls"])
                - int(setup_meta["setup_oracle_calls"])
                - int(oracle_audit["forge_and_qual_oracle_calls"]),
            ),
            compute_sec=float(oracle_audit["compute_sec"]),
            wall_sec=float(wall_sec),
            input_tokens=int(usage.get("input_tokens", 0)),
            output_tokens=int(usage.get("output_tokens", 0)),
            forge_and_qual_calls=int(oracle_audit["forge_and_qual_oracle_calls"]),
        )
        ep_outcome = EpisodeOutcome(
            task_id=st.stage_id,
            gen_id=bundle.gen_id if bundle is not None else "gen_0000",
            bundle_digest=bundle.bundle_digest if bundle is not None else arm_name,
            passed=bool(oracle_audit["passed"]),
            primary_score=float(oracle_audit["primary_score"]),
            higher_is_better=True,
            faults=tuple(oracle_audit["faults"]),
            cost=ep_cost,
            privileged_feedback={
                "domain": st.domain,
                "stage_id": st.stage_id,
                "high_fidelity_audit": oracle_audit["high_fidelity_audit"],
                "l5_replicates": oracle_audit["l5_replicates"],
            },
            extra={"domain": st.domain, "arm": arm_name},
        )
        if arm_name == "metron_outer" and bundle is not None:
            diag = diagnose(bundle, [ep_outcome])
            export_sdpo_record(sdpo_path, ep_outcome, diag, None)
            if not ep_outcome.passed and ep_outcome.faults:
                bundle = apply_mutation(
                    bundle,
                    HarnessMutation(
                        mutation_axis="context_episodic",
                        mutation_target=f"epi_{st.stage_id}",
                        summary=f"Record diagnostic lesson from {st.stage_id}",
                        payload={
                            "entry_id": f"epi_{st.stage_id}",
                            "task_id": st.stage_id,
                            "domain": st.domain,
                            "fault_codes": list(ep_outcome.faults),
                            "signature": "+".join(sorted(set(ep_outcome.faults))),
                            "lesson": f"Stage {st.stage_id} failed with {ep_outcome.faults}; verify physics & reality gates.",
                            "evidence_ref": f"stage:{st.stage_id}",
                        },
                        evidence_refs=(st.stage_id,),
                    ),
                    arm_dir / "outer_bundles",
                    gen_id=f"gen_{st.stage_num:04d}",
                )

        prior_oracle_stores.append(oracle_store)
        row = {
            "stage_id": st.stage_id,
            "arm": arm_name,
            "exit_code": rc,
            "timed_out": timed_out,
            "wall_sec": round(wall_sec, 2),
            "passed": bool(oracle_audit["passed"]),
            "primary_score": float(oracle_audit["primary_score"]),
            "target_primary": float(oracle_audit["target_primary"]),
            "faults": oracle_audit["faults"],
            "out_of_sandbox_reads": int(sandbox_audit.get("out_of_sandbox_reads", 0)),
            "cost": ep_cost.to_dict(),
            "sandbox_audit": sandbox_audit,
            "oracle_audit": oracle_audit,
            "completed_at": _utc_now(),
        }
        _append_jsonl(ckpt_path, row)
        stage_rows.append(row)

    return {
        "arm": arm_name,
        "stages": stage_rows,
        "total_out_of_sandbox_reads": sum(int(r["out_of_sandbox_reads"]) for r in stage_rows),
    }


def _row_to_outcome(row: Mapping[str, Any]) -> EpisodeOutcome:
    return EpisodeOutcome(
        task_id=str(row["stage_id"]),
        gen_id=str(row.get("arm", "live")),
        bundle_digest=str(row.get("arm", "live")),
        passed=bool(row["passed"]),
        primary_score=float(row["primary_score"]),
        higher_is_better=True,
        faults=tuple(str(f) for f in row.get("faults", ())),
        cost=EpisodeCost.from_dict(row.get("cost", {})),
    )


def _render_live_summary_md(report: Mapping[str, Any]) -> str:
    lines = [
        "# Metron Continual Scientific Ladder — Live Multi-Arm Report",
        "",
        f"- **Generated:** `{report['generated_at']}`",
        f"- **Model:** `{report['model']}` (`profile={report['profile']}`, `reasoning={report['reasoning_effort']}`)",
        f"- **Stages:** `{', '.join(report['stage_ids'])}`",
        "",
        "| Arm | Pass Rate | Avg Score | FGT (Pass) | FGT (Score) | FWT (Score) | Cumulative CPG | Out-of-Sandbox Reads | Total Oracle Calls |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm_name, am in report["arms"].items():
        lm = am["long_horizon_metrics"]
        lines.append(
            f"| `{arm_name}` | {lm['avg_pass_rate']*100:.1f}% | {lm['avg_primary_score']:.5f} "
            f"| {lm['pass_forgetting_fgt']:.4f} | {lm['score_forgetting_fgt']:.4f} "
            f"| {lm['fwt_score']:+.5f} | {lm['cumulative_cpg']:+.5f} "
            f"| {am['total_out_of_sandbox_reads']} | {lm['cumulative_cost']['total_oracle_calls']} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_live_ladder(
    *,
    arms: Sequence[str],
    model: str = DEFAULT_MODEL,
    profile: str = DEFAULT_PROFILE,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    stage_ids: Sequence[str] | None = None,
    out_dir: Path | None = None,
    tmp_dir: Path = DEFAULT_TMP_ROOT,
    timeout_sec: int = 900,
    resume: bool = True,
) -> dict[str, Any]:
    """Execute live OS-sandboxed Codex arms in parallel across the 6-stage scientific ladder."""
    all_stages = build_scientific_ladder()
    if stage_ids:
        wanted = set(stage_ids)
        stages = [st for st in all_stages if st.stage_id in wanted]
    else:
        stages = all_stages

    normalized_arms = []
    for a in arms:
        key = ARM_ALIASES.get(a.strip().lower())
        if key is None:
            raise ValueError(f"Unknown arm '{a}'. Valid arms: {list(ALL_LIVE_ARMS)}")
        if key not in normalized_arms:
            normalized_arms.append(key)

    run_dir = (
        out_dir.resolve()
        if out_dir is not None
        else (DEFAULT_OUT_ROOT / f"live_{model.replace('/', '_')}").resolve()
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tmp_dir).resolve()
    tmp_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    raw_arm_results: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(normalized_arms)) as pool:
        futs = {
            pool.submit(
                _run_live_arm,
                arm_name=arm_name,
                stages=stages,
                out_dir=run_dir,
                tmp_dir=tmp_dir,
                model=model,
                profile=profile,
                reasoning_effort=reasoning_effort,
                timeout_sec=timeout_sec,
                resume=resume,
                sibling_arms=normalized_arms,
            ): arm_name
            for arm_name in normalized_arms
        }
        for fut in concurrent.futures.as_completed(futs):
            aname = futs[fut]
            raw_arm_results[aname] = fut.result()

    cold_outcomes: dict[str, EpisodeOutcome] | None = None
    if "cold_start" in raw_arm_results:
        cold_outcomes = {
            r["stage_id"]: _row_to_outcome(r) for r in raw_arm_results["cold_start"]["stages"]
        }

    arms_report: dict[str, Any] = {}
    for arm_name in normalized_arms:
        rows = raw_arm_results[arm_name]["stages"]
        eval_matrix = [{r["stage_id"]: _row_to_outcome(r)} for r in rows]
        if rows:
            eval_matrix.append({r["stage_id"]: _row_to_outcome(r) for r in rows})
        lm = compute_long_horizon_metrics(
            eval_matrix,
            cold_start_outcomes=cold_outcomes,
            regression_budget=RegressionBudget(max_pass_forgetting=0.0, max_score_forgetting=0.02),
        )
        arms_report[arm_name] = {
            "total_out_of_sandbox_reads": raw_arm_results[arm_name]["total_out_of_sandbox_reads"],
            "long_horizon_metrics": lm.to_dict(),
            "stages": rows,
        }

    report = {
        "generated_at": _utc_now(),
        "model": model,
        "profile": profile,
        "reasoning_effort": reasoning_effort,
        "wall_sec": round(time.monotonic() - t0, 2),
        "stage_ids": [st.stage_id for st in stages],
        "arms": arms_report,
    }
    (run_dir / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (run_dir / "summary.md").write_text(_render_live_summary_md(report), encoding="utf-8")
    return report


# =============================================================================
# 8. CLI Entrypoint (`--verify-ladder`, `--run-live`, `--serve-mcp`)
# =============================================================================


def _serve_stage_mcp(
    *,
    stage_id: str,
    workspace: Path,
    session_id: str,
    role: str,
    candidate_root: Path | None,
) -> int:
    stage = get_stage_by_id(stage_id)
    pack = stage.pack_factory()
    kwargs: dict[str, Any] = {
        "workspace": workspace,
        "domain_pack": pack,
        "session_id": session_id,
        "role": role,
    }
    if candidate_root is not None and _cli_mcp_supports_candidate_root():
        kwargs["candidate_root"] = candidate_root
    server, harness = build_mcp_server(**kwargs)
    try:
        server.run()
    finally:
        harness.close()
    return 0


def _parse_arms_arg(raw_arms: str | Sequence[str]) -> list[str]:
    if isinstance(raw_arms, str):
        items = [x.strip() for x in raw_arms.split(",") if x.strip()]
    else:
        items = []
        for token in raw_arms:
            items.extend(x.strip() for x in str(token).split(",") if x.strip())
    return items or list(ALL_LIVE_ARMS)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Metron Continual Scientific Ladder (6-Stage Physically Grounded Benchmark)"
    )
    parser.add_argument(
        "--verify-ladder",
        action="store_true",
        help="Run deterministic zero-LLM verification across all 6 stages + OuterHarnessEngine.",
    )
    parser.add_argument(
        "--verify-json-out",
        type=Path,
        default=None,
        help="Optional path to save --verify-ladder JSON report.",
    )
    parser.add_argument(
        "--run-live",
        action="store_true",
        help="Run live OS-sandboxed Codex multi-arm experiment across the 6-stage ladder.",
    )
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--profile", type=str, default=DEFAULT_PROFILE)
    parser.add_argument("--reasoning-effort", type=str, default=DEFAULT_REASONING_EFFORT)
    parser.add_argument(
        "--arms",
        type=str,
        default="cold_start,text_only,metron_outer",
        help="Comma-separated arms (cold_start,icl_feedback,text_only,metron_outer).",
    )
    parser.add_argument(
        "--stages",
        type=str,
        default=None,
        help="Optional comma-separated subset of stage IDs.",
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--tmp-dir", type=Path, default=DEFAULT_TMP_ROOT)
    parser.add_argument("--timeout-sec", type=int, default=900)
    parser.add_argument("--no-resume", action="store_true")

    # Internal stdio MCP server mode for wrapped L3/L4/L5 stages
    parser.add_argument("--serve-mcp", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--stage", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--workspace", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--candidate-root", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--session-id", type=str, default="sci-ladder-mcp", help=argparse.SUPPRESS)
    parser.add_argument("--role", type=str, default="agent", choices=["agent", "scientist"], help=argparse.SUPPRESS)

    args = parser.parse_args(argv)

    if args.serve_mcp:
        if not args.stage or not args.workspace:
            parser.error("--serve-mcp requires --stage and --workspace.")
        return _serve_stage_mcp(
            stage_id=args.stage,
            workspace=args.workspace,
            session_id=args.session_id,
            role=args.role,
            candidate_root=args.candidate_root,
        )

    if args.verify_ladder:
        report = verify_scientific_ladder()
        if args.verify_json_out is not None:
            args.verify_json_out.parent.mkdir(parents=True, exist_ok=True)
            args.verify_json_out.write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report.get("all_checks_passed") else 1

    if args.run_live:
        arms = _parse_arms_arg(args.arms)
        stage_ids = (
            [s.strip() for s in args.stages.split(",") if s.strip()]
            if args.stages
            else None
        )
        report = run_live_ladder(
            arms=arms,
            model=args.model,
            profile=args.profile,
            reasoning_effort=args.reasoning_effort,
            stage_ids=stage_ids,
            out_dir=args.out_dir,
            tmp_dir=args.tmp_dir,
            timeout_sec=args.timeout_sec,
            resume=not args.no_resume,
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
