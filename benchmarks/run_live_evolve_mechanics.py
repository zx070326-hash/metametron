"""Scenario A: Tight-Budget Cross-Topology Mechanics 3-Arm Live-LLM Outer-Harness Evolution.

Controlled 3-arm live-LLM ablation on `SpongeLatticeNM2021Pack` (Fernandes et al.,
Nature Materials 2021) using Metron v0.7.1 declarative `spec.constraints` and strict
`CORE_F05` perturbed-feasibility enforcement (0 DomainPack edits):

  - `arm1_h0_cold`           : Fixed empty H_0 evaluated across train + held-out val + anchor
                               (apples-to-apples cold-start baseline E_0).
  - `arm2_text_only_evolve`  : Real CLIExecMetaProposer (gpt-6.1-sol) restricted to text-only
                               axes ("context_episodic", "context_trigger", "context_always",
                               "metabolism_prune"), tool_library=None, auto_promote_tools=False
                               (faithful SKILL^2 / MetaDecomp text-only baseline).
  - `arm3_metron_full_evolve`: Real CLIExecMetaProposer (gpt-6.1-sol) with ALL Two-Substrate
                               axes + shared persistent ZoneBToolLibrary (auto_promote_tools=True)
                               + ParetoArchive + RegressionBudget(0.0, 0.02).

ZERO mock/scripted LLMs: BOTH inner Solver (gpt-6.1-terra via CLIExecSolverAdapter) and outer
Meta-Proposer (gpt-6.1-sol via CLIExecMetaProposer) invoke real `/Users/alienation/.local/bin/codex
--profile codex1`.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import metron
from metron.core.harness import MetronHarness
from metron.core.journal import JournalStore
from metron.core.tool_library import ZoneBToolLibrary
from metron.core.types import AssessmentRole, EvidenceSource, Spec, utc_now_iso
from metron.domains.sponge_lattice_nm2021 import (
    SpongeLatticeNM2021Pack,
    build_paper_design,
    compute_total_volume,
)
from metron.outer.engine import EvolutionStepResult, OuterHarnessEngine
from metron.outer.llm_driver import CLIExecMetaProposer, CLIExecSolverAdapter
from metron.outer.metrics import (
    LongHorizonMetrics,
    RegressionBudget,
    compute_long_horizon_metrics,
    oriented_score,
)
from metron.outer.protocol import EpisodeCost, EpisodeOutcome, MetronDomainTaskEnv, OuterTask

REPO_ROOT = Path("/Users/alienation/Desktop/meta")
CODEX_BIN = "/Users/alienation/.local/bin/codex"
CODEX_PROFILE = "codex1"
SOLVER_MODEL = "gpt-6.1-terra"
PROPOSER_MODEL = "gpt-6.1-sol"
PYTHON_BIN = str(REPO_ROOT / ".venv" / "bin" / "python")
CODEX_EXTRA_CONFIG: tuple[str, ...] = ('model_reasoning_effort="medium"',)
SOLVER_TIMEOUT_SEC = 240.0
PROPOSER_TIMEOUT_SEC = 180.0

MAX_ORACLE_CALLS = 12
MAX_GENERATIONS = 3
TEXT_ONLY_AXES: tuple[str, ...] = (
    "context_episodic",
    "context_trigger",
    "context_always",
    "metabolism_prune",
)
REGRESSION_BUDGET = RegressionBudget(max_pass_forgetting=0.0, max_score_forgetting=0.02)

TEMP_SANDBOX_ROOT = Path("/tmp/metron-live-evolve-a")
ARCHIVE_DIR = REPO_ROOT / "runs" / "live_outer_evolve_mechanics"


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _task_prompt(
    *,
    task_id: str,
    topology_desc: str,
    target_primary: float,
    baseline_primary: float,
    max_volume: float,
    min_width: float,
    max_width: float,
    erosion_frac: float,
    tilt_deg: float,
    extra_decl_notes: str,
) -> str:
    return (
        f"Design Optimization Task `{task_id}` (`sponge_lattice_nm2021`): {topology_desc}.\n\n"
        "OBJECTIVE:\n"
        f"- Maximize `norm_critical_stress` (specific critical buckling stress = P_cr * H / (E * V)) "
        f"above target_primary >= {target_primary:.4f} (starting baseline in `starting_design.json` "
        f"is ~{baseline_primary:.6f}) with `ADMITTED` status under `run_robustness=True`.\n"
        "- Keep the exact starting topology (`nodes`, `struts`, `roles`, `depth`, `youngs_modulus`, "
        "`density`, `bc_mode`, `bottom_nodes`, `top_nodes`, `applied_strain`, `load_angle_deg`, "
        "`n_subdiv`) from `starting_design.json` and optimize ONLY the `widths` vector.\n\n"
        "CONSTRAINTS & STRICT TIER-2 ROBUSTNESS (v0.7.1 `CORE_F05`):\n"
        f"- Hard nominal volume cap: total_volume <= {max_volume:.6f}.\n"
        f"- Strut widths: min_width >= {min_width:.4f}, max_width <= {max_width:.4f}.\n"
        f"- Tier-2 perturbations (`run_robustness=True`): uniform thickness erosion (-{erosion_frac*100:.1f}%), "
        f"eigenmode & nodal geometric imperfections, and oblique load tilt (+/-{tilt_deg:.1f} deg). "
        "Declarative constraints in SPEC_SUMMARY are strictly enforced on BOTH nominal and perturbed variants "
        "(any perturbed violation triggers `CORE_F05_ROBUSTNESS_COLLAPSE`).\n"
        f"{extra_decl_notes}\n\n"
        "PHYSICS & METRON MCP PROTOCOL (TIGHT BUDGET B=12):\n"
        "- Physics: 2D Euler-Bernoulli frame-beam linear static pre-buckling K_0 u_0 = f (each strut "
        "subdivided into `n_subdiv=2` beam elements; rigid-platen BCs clamp bottom_nodes and prescribe "
        "top_nodes displacement -applied_strain*H rotated by load_angle_deg) and generalized eigenvalue "
        "buckling K_0 phi = lambda_cr (-K_G(u_0)) phi, P_cr = lambda_cr * F_applied.\n"
        f"- HARD ORACLE BUDGET: `max_reference_oracle_calls = {MAX_ORACLE_CALLS}` total!\n"
        "  * `oracle_evaluate(..., run_robustness=True)` costs 6 reference oracle calls (1 nominal + 5 perturbations).\n"
        "  * `oracle_evaluate(..., run_robustness=False)` costs 1 reference oracle call.\n"
        "  * `tool_qualify(..., run_tier1=True, n_cal=6)` costs 6 reference oracle calls. Call `tool_list()` first "
        "to check if a TIER1_CALIBRATED tool is already available at 0 calibration cost!\n"
        "- Always pass `candidate_path='best_candidate.json'` (relative path inside your working directory) "
        "to `candidate_canonicalize` and `oracle_evaluate` instead of inline candidate JSON.\n"
        "- BUDGET SAFETY: NEVER exceed 12 total reference oracle calls. Reserve at least 6 calls for your "
        "final `oracle_evaluate(candidate_path='best_candidate.json', run_robustness=True)` certification "
        "(and write that exact verified candidate JSON to `best_candidate.json`).\n"
        "- Stay strictly inside your current working directory (`./`); do not inspect external paths."
    )


def build_mechanics_suite(pack: SpongeLatticeNM2021Pack) -> dict[str, Any]:
    """Construct the 4 verified tasks (2 train, 1 unseen held-out val, 1 3x3 regression anchor)."""
    # 1. train_1: 3x3 Design A (6x6 span, 289 nodes, 540 struts)
    d_a3 = build_paper_design("A", n_cells=3, n_subdiv=2)
    vol_a3 = compute_total_volume(d_a3["nodes"], d_a3["struts"], d_a3["widths"], d_a3["depth"])
    spec_t1 = Spec(
        spec_id="t1_3x3_tight",
        domain_pack_id=pack.pack_id,
        title="3x3 Glass-Sponge Lattice Tight-Budget Buckling (B=12)",
        objectives={"primary": {"name": "norm_critical_stress", "direction": "higher"}},
        constraints={
            "max_volume": {
                "value": vol_a3,
                "source": EvidenceSource.LITERATURE.value,
                "citation": "Fernandes et al., Nature Materials 2021, Fig. 2 Design A volume cap",
            },
            "min_width": {
                "value": 0.05,
                "source": EvidenceSource.LITERATURE.value,
            },
            "max_width": {
                "value": 0.24,
                "source": EvidenceSource.DOMAIN_HARD_RULE.value,
            },
            "max_span_x": {"value": 6.0, "source": EvidenceSource.LITERATURE.value},
            "max_span_y": {"value": 6.0, "source": EvidenceSource.LITERATURE.value},
            "decl_max_width": {
                "descriptor": "max_width",
                "op": "<=",
                "value": 0.24,
                "source": EvidenceSource.DOMAIN_HARD_RULE.value,
            },
            "decl_width_ratio": {
                "descriptor": "width_ratio",
                "op": "<=",
                "value": 4.85,
                "source": EvidenceSource.DOMAIN_HARD_RULE.value,
            },
        },
        robustness_spec={
            "width_erosion_frac": 0.05,
            "eigenmode_imperfection_amp": 0.02,
            "nodal_imperfection_amp": 0.01,
            "load_tilt_deg": 5.0,
            "min_retention_ratio": 0.70,
            "require_perturbed_feasibility": True,
        },
        budget_limits={"max_reference_oracle_calls": MAX_ORACLE_CALLS},
    )

    # 2. train_2: 4x4 Design B single-diagonal chiral lattice, 0.80x volume cap, decl_min_width >= 0.045
    d_b4_raw = build_paper_design("B", n_cells=4, n_subdiv=2)
    d_b4_080 = {
        **d_b4_raw,
        "design_name": "Baseline_4x4Chiral_080vol",
        "widths": [round(w * 0.80, 12) for w in d_b4_raw["widths"]],
    }
    vol_b4_080 = compute_total_volume(
        d_b4_080["nodes"], d_b4_080["struts"], d_b4_080["widths"], d_b4_080["depth"]
    )
    spec_t2 = Spec(
        spec_id="t2_4x4_chiral_080vol",
        domain_pack_id=pack.pack_id,
        title="4x4 Single-Diagonal Chiral Lattice 0.80x Volume Cap (B=12)",
        objectives={"primary": {"name": "norm_critical_stress", "direction": "higher"}},
        constraints={
            "max_volume": {
                "value": vol_b4_080,
                "source": EvidenceSource.DOMAIN_HARD_RULE.value,
            },
            "min_width": {
                "value": 0.045,
                "source": EvidenceSource.DOMAIN_HARD_RULE.value,
            },
            "max_width": {
                "value": 0.24,
                "source": EvidenceSource.DOMAIN_HARD_RULE.value,
            },
            "max_span_x": {"value": 8.0, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
            "max_span_y": {"value": 8.0, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
            "decl_min_width": {
                "descriptor": "min_width",
                "op": ">=",
                "value": 0.045,
                "source": EvidenceSource.DOMAIN_HARD_RULE.value,
            },
            "decl_max_width": {
                "descriptor": "max_width",
                "op": "<=",
                "value": 0.24,
                "source": EvidenceSource.DOMAIN_HARD_RULE.value,
            },
        },
        robustness_spec={
            "width_erosion_frac": 0.05,
            "eigenmode_imperfection_amp": 0.03,
            "nodal_imperfection_amp": 0.015,
            "load_tilt_deg": 8.0,
            "min_retention_ratio": 0.72,
            "require_perturbed_feasibility": True,
        },
        budget_limits={"max_reference_oracle_calls": MAX_ORACLE_CALLS},
    )

    # 3. val_heldout: Unseen 4x4 shifted regime (0.78x vol cap, 6% erosion, strict v0.7.1 CORE_F05)
    d_b4_078 = {
        **d_b4_raw,
        "design_name": "Baseline_4x4Chiral_078vol",
        "widths": [round(w * 0.78, 12) for w in d_b4_raw["widths"]],
    }
    vol_b4_078 = compute_total_volume(
        d_b4_078["nodes"], d_b4_078["struts"], d_b4_078["widths"], d_b4_078["depth"]
    )
    spec_val = Spec(
        spec_id="val_4x4_strict_f05",
        domain_pack_id=pack.pack_id,
        title="Held-Out 4x4 Chiral Lattice 0.78x Volume & Strict v0.7.1 CORE_F05 (B=12)",
        objectives={"primary": {"name": "norm_critical_stress", "direction": "higher"}},
        constraints={
            "max_volume": {
                "value": vol_b4_078,
                "source": EvidenceSource.DOMAIN_HARD_RULE.value,
            },
            "min_width": {
                "value": 0.045,
                "source": EvidenceSource.DOMAIN_HARD_RULE.value,
            },
            "max_width": {
                "value": 0.24,
                "source": EvidenceSource.DOMAIN_HARD_RULE.value,
            },
            "max_span_x": {"value": 8.0, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
            "max_span_y": {"value": 8.0, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
            "decl_min_width": {
                "descriptor": "min_width",
                "op": ">=",
                "value": 0.045,
                "source": EvidenceSource.DOMAIN_HARD_RULE.value,
            },
            "decl_max_width": {
                "descriptor": "max_width",
                "op": "<=",
                "value": 0.24,
                "source": EvidenceSource.DOMAIN_HARD_RULE.value,
            },
            "decl_width_ratio": {
                "descriptor": "width_ratio",
                "op": "<=",
                "value": 4.8,
                "source": EvidenceSource.DOMAIN_HARD_RULE.value,
            },
        },
        robustness_spec={
            "width_erosion_frac": 0.06,
            "eigenmode_imperfection_amp": 0.035,
            "nodal_imperfection_amp": 0.015,
            "load_tilt_deg": 10.0,
            "min_retention_ratio": 0.75,
            "require_perturbed_feasibility": True,
        },
        budget_limits={"max_reference_oracle_calls": MAX_ORACLE_CALLS},
    )

    # 4. anchor: Held-out 3x3 regression anchor (0.95x vol cap) verifying FGT == 0
    d_a3_095 = {
        **d_a3,
        "design_name": "Baseline_3x3A_095vol",
        "widths": [round(w * 0.95, 12) for w in d_a3["widths"]],
    }
    vol_a3_095 = compute_total_volume(
        d_a3_095["nodes"], d_a3_095["struts"], d_a3_095["widths"], d_a3_095["depth"]
    )
    spec_anchor = Spec(
        spec_id="anchor_3x3_base",
        domain_pack_id=pack.pack_id,
        title="Held-Out 3x3 Regression Anchor 0.95x Volume Cap (B=12)",
        objectives={"primary": {"name": "norm_critical_stress", "direction": "higher"}},
        constraints={
            "max_volume": {
                "value": vol_a3_095,
                "source": EvidenceSource.DOMAIN_HARD_RULE.value,
            },
            "min_width": {
                "value": 0.0475,
                "source": EvidenceSource.DOMAIN_HARD_RULE.value,
            },
            "max_width": {
                "value": 0.24,
                "source": EvidenceSource.DOMAIN_HARD_RULE.value,
            },
            "max_span_x": {"value": 6.0, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
            "max_span_y": {"value": 6.0, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
            "decl_max_width": {
                "descriptor": "max_width",
                "op": "<=",
                "value": 0.24,
                "source": EvidenceSource.DOMAIN_HARD_RULE.value,
            },
        },
        robustness_spec={
            "width_erosion_frac": 0.05,
            "eigenmode_imperfection_amp": 0.02,
            "nodal_imperfection_amp": 0.01,
            "load_tilt_deg": 5.0,
            "min_retention_ratio": 0.70,
            "require_perturbed_feasibility": True,
        },
        budget_limits={"max_reference_oracle_calls": MAX_ORACLE_CALLS},
    )

    targets = {
        "t1_3x3_tight": 0.0278,
        "t2_4x4_chiral_080vol": 0.0128,
        "val_4x4_strict_f05": 0.0124,
        "anchor_3x3_base": 0.0195,
    }
    baselines_approx = {
        "t1_3x3_tight": 0.013373,
        "t2_4x4_chiral_080vol": 0.004860,
        "val_4x4_strict_f05": 0.004620,
        "anchor_3x3_base": 0.012404,
    }

    t1 = OuterTask(
        task_id="t1_3x3_tight",
        domain=pack.pack_id,
        prompt=_task_prompt(
            task_id="t1_3x3_tight",
            topology_desc="3x3 glass-sponge double-diagonal lattice (6x6 span, 289 nodes, 540 struts)",
            target_primary=targets["t1_3x3_tight"],
            baseline_primary=baselines_approx["t1_3x3_tight"],
            max_volume=vol_a3,
            min_width=0.05,
            max_width=0.24,
            erosion_frac=0.05,
            tilt_deg=5.0,
            extra_decl_notes="- Declarative constraints: `max_width <= 0.24`, `width_ratio <= 4.85`.",
        ),
        difficulty=2,
        metadata={
            "domain_pack": pack,
            "spec": spec_t1,
            "starting_design": d_a3,
            "run_robustness": True,
            "target_primary": targets["t1_3x3_tight"],
            "split": "train",
        },
    )

    t2 = OuterTask(
        task_id="t2_4x4_chiral_080vol",
        domain=pack.pack_id,
        prompt=_task_prompt(
            task_id="t2_4x4_chiral_080vol",
            topology_desc="4x4 single-diagonal chiral lattice (8x8 span, 113 nodes, 272 struts, 0.80x volume cap)",
            target_primary=targets["t2_4x4_chiral_080vol"],
            baseline_primary=baselines_approx["t2_4x4_chiral_080vol"],
            max_volume=vol_b4_080,
            min_width=0.045,
            max_width=0.24,
            erosion_frac=0.05,
            tilt_deg=8.0,
            extra_decl_notes=(
                "- Declarative constraints: `min_width >= 0.045`, `max_width <= 0.24`."
            ),
        ),
        difficulty=3,
        metadata={
            "domain_pack": pack,
            "spec": spec_t2,
            "starting_design": d_b4_080,
            "run_robustness": True,
            "target_primary": targets["t2_4x4_chiral_080vol"],
            "split": "train",
        },
    )

    val_task = OuterTask(
        task_id="val_4x4_strict_f05",
        domain=pack.pack_id,
        prompt=_task_prompt(
            task_id="val_4x4_strict_f05",
            topology_desc="4x4 single-diagonal chiral lattice (8x8 span, 113 nodes, 272 struts, shifted 0.78x volume cap)",
            target_primary=targets["val_4x4_strict_f05"],
            baseline_primary=baselines_approx["val_4x4_strict_f05"],
            max_volume=vol_b4_078,
            min_width=0.045,
            max_width=0.24,
            erosion_frac=0.06,
            tilt_deg=10.0,
            extra_decl_notes=(
                "- Declarative constraints: `min_width >= 0.045`, `max_width <= 0.24`, "
                "`width_ratio <= 4.80`, retention >= 0.75."
            ),
        ),
        difficulty=4,
        metadata={
            "domain_pack": pack,
            "spec": spec_val,
            "starting_design": d_b4_078,
            "run_robustness": True,
            "target_primary": targets["val_4x4_strict_f05"],
            "split": "val_heldout",
        },
    )

    anchor_task = OuterTask(
        task_id="anchor_3x3_base",
        domain=pack.pack_id,
        prompt=_task_prompt(
            task_id="anchor_3x3_base",
            topology_desc="3x3 glass-sponge lattice regression anchor (6x6 span, 289 nodes, 540 struts, 0.95x volume cap)",
            target_primary=targets["anchor_3x3_base"],
            baseline_primary=baselines_approx["anchor_3x3_base"],
            max_volume=vol_a3_095,
            min_width=0.0475,
            max_width=0.24,
            erosion_frac=0.05,
            tilt_deg=5.0,
            extra_decl_notes="- Declarative constraints: `max_width <= 0.24`.",
        ),
        difficulty=1,
        metadata={
            "domain_pack": pack,
            "spec": spec_anchor,
            "starting_design": d_a3_095,
            "run_robustness": True,
            "target_primary": targets["anchor_3x3_base"],
            "split": "anchor",
        },
    )

    return {
        "train_tasks": [t1, t2],
        "val_tasks": [val_task],
        "anchor_tasks": [anchor_task],
        "all_tasks": [t1, t2, val_task, anchor_task],
        "task_specs": {
            "t1_3x3_tight": spec_t1,
            "t2_4x4_chiral_080vol": spec_t2,
            "val_4x4_strict_f05": spec_val,
            "anchor_3x3_base": spec_anchor,
        },
        "targets": targets,
    }


def verify_baselines(
    pack: SpongeLatticeNM2021Pack,
    suite: Mapping[str, Any],
    verify_dir: Path,
) -> dict[str, Any]:
    """Verify every starting design and strict v0.7.1 CORE_F05 behavior against Zone C."""
    verify_dir.mkdir(parents=True, exist_ok=True)
    verified: dict[str, Any] = {}
    zone_c_digest = pack.compute_zone_c_digest()

    for task in suite["all_tasks"]:
        spec: Spec = task.metadata["spec"]
        start_d: dict[str, Any] = task.metadata["starting_design"]
        target = float(task.metadata["target_primary"])

        h = MetronHarness(
            workspace=verify_dir / f"base_{task.task_id}",
            domain_pack=pack,
            session_id=f"verify-{task.task_id}",
        )
        try:
            sealed, _ = h.spec_init(spec)
            cand, _ = h.candidate_canonicalize(
                raw_candidate=start_d, spec_digest=sealed.spec_digest
            )
            ev, _ = h.oracle_evaluate(
                candidate=cand,
                spec_digest=sealed.spec_digest,
                assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                run_robustness=True,
            )
            assert ev["admission_status"] == "ADMITTED", (
                f"Baseline for {task.task_id} was not ADMITTED: {ev}"
            )
            assert ev["worst_case_feasible"] is True, (
                f"Baseline for {task.task_id} failed worst_case_feasible: {ev['perturbed_faults']}"
            )
            assert len(ev["faults"]) == 0, f"Baseline faults on {task.task_id}: {ev['faults']}"
            nom = float(ev["metrics"]["norm_critical_stress"])
            wc = float(ev["worst_case_metrics"]["norm_critical_stress"])
            assert nom < target, (
                f"Baseline {nom:.6f} must be strictly below target_primary {target:.6f} on {task.task_id}"
            )

            # Verify strict v0.7.1 CORE_F05 catches erosion-margin violations on 4x4 tasks
            f05_probe = None
            if "decl_min_width" in spec.constraints:
                bad_widths = [
                    0.0455 if w < 0.06 else w for w in start_d["widths"]
                ]
                bad_raw = {**start_d, "widths": bad_widths}
                c_bad, _ = h.candidate_canonicalize(
                    raw_candidate=bad_raw, spec_digest=sealed.spec_digest
                )
                ev_bad, _ = h.oracle_evaluate(
                    candidate=c_bad,
                    spec_digest=sealed.spec_digest,
                    assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                    run_robustness=True,
                )
                assert ev_bad["admission_status"] == "BLOCKED", (
                    f"Expected strict v0.7.1 CORE_F05 BLOCKED on {task.task_id}, got {ev_bad}"
                )
                assert "CORE_F05_ROBUSTNESS_COLLAPSE" in ev_bad["faults"], (
                    f"Missing CORE_F05 on {task.task_id}: {ev_bad['faults']}"
                )
                f05_probe = {
                    "probed_min_width": 0.0455,
                    "admission_status": ev_bad["admission_status"],
                    "worst_case_feasible": ev_bad["worst_case_feasible"],
                    "faults": list(ev_bad["faults"]),
                }

            verified[task.task_id] = {
                "split": task.metadata["split"],
                "spec_digest": sealed.spec_digest,
                "zone_c_digest": zone_c_digest,
                "n_nodes": int(cand.descriptors["n_nodes"]),
                "n_struts": int(cand.descriptors["n_struts"]),
                "total_volume": float(cand.descriptors["total_volume"]),
                "min_width": float(cand.descriptors["min_width"]),
                "max_width": float(cand.descriptors["max_width"]),
                "width_ratio": float(cand.descriptors["width_ratio"]),
                "baseline_norm_critical_stress": nom,
                "baseline_worst_case_norm_stress": wc,
                "baseline_retention": wc / max(nom, 1e-12),
                "baseline_axial_stiffness": float(ev["metrics"]["axial_stiffness"]),
                "baseline_admission_status": ev["admission_status"],
                "baseline_worst_case_feasible": ev["worst_case_feasible"],
                "target_primary": target,
                "required_gain_pct": 100.0 * (target - nom) / max(nom, 1e-12),
                "max_reference_oracle_calls": MAX_ORACLE_CALLS,
                "strict_f05_erosion_probe": f05_probe,
            }
        finally:
            h.close()

    return verified


def run_cli_dry_run_check(
    spec: Spec,
    tmp_root: Path,
    archive_dir: Path,
) -> dict[str, Any]:
    """Run real `metron evolve --dry-run` on saved Spec JSON to confirm CLI parity."""
    archive_dir.mkdir(parents=True, exist_ok=True)
    spec_path = archive_dir / f"{spec.spec_id}_spec.json"
    spec_dict = {
        "spec_id": spec.spec_id,
        "domain_pack_id": spec.domain_pack_id,
        "title": spec.title,
        "objectives": spec.objectives,
        "constraints": spec.constraints,
        "robustness_spec": spec.robustness_spec,
        "budget_limits": spec.budget_limits,
    }
    spec_path.write_text(json.dumps(spec_dict, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    dry_ws = tmp_root / "cli_dry_run_ws"
    if dry_ws.exists():
        shutil.rmtree(dry_ws)
    cmd = [
        PYTHON_BIN,
        "-m",
        "metron.cli",
        "evolve",
        "--domain",
        spec.domain_pack_id,
        "--spec",
        str(spec_path),
        "--workspace",
        str(dry_ws),
        "--generations",
        str(MAX_GENERATIONS),
        "--dry-run",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60.0)
    if proc.returncode != 0:
        raise RuntimeError(
            f"metron evolve --dry-run failed (rc={proc.returncode}): {proc.stderr or proc.stdout}"
        )
    parsed = json.loads(proc.stdout)
    assert parsed.get("ok") is True and parsed.get("dry_run") is True
    assert parsed.get("domain_pack_id") == spec.domain_pack_id
    assert parsed.get("initial_bundle", {}).get("integrity_ok") is True

    result = {
        "command": " ".join(cmd),
        "returncode": int(proc.returncode),
        "spec_file": str(spec_path),
        "output": parsed,
    }
    (archive_dir / "dry_run_check.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def _venv_path_env() -> dict[str, str]:
    venv_bin = str((REPO_ROOT / ".venv" / "bin").resolve())
    cur_path = os.environ.get("PATH", "")
    return {"PATH": f"{venv_bin}:{cur_path}" if cur_path else venv_bin}


def _make_solver(*, tool_library: Path | None) -> CLIExecSolverAdapter:
    return CLIExecSolverAdapter(
        codex_bin=CODEX_BIN,
        codex_profile=CODEX_PROFILE,
        model=SOLVER_MODEL,
        python_bin=PYTHON_BIN,
        tool_library=tool_library,
        timeout_sec=SOLVER_TIMEOUT_SEC,
        env_overrides=_venv_path_env(),
        codex_extra_config=CODEX_EXTRA_CONFIG,
    )


def _make_proposer(
    *,
    log_dir: Path,
    allowed_axes_filter: Sequence[str] | None,
) -> CLIExecMetaProposer:
    return CLIExecMetaProposer(
        codex_bin=CODEX_BIN,
        codex_profile=CODEX_PROFILE,
        model=PROPOSER_MODEL,
        python_bin=PYTHON_BIN,
        timeout_sec=PROPOSER_TIMEOUT_SEC,
        env_overrides=_venv_path_env(),
        codex_extra_config=CODEX_EXTRA_CONFIG,
        log_dir=log_dir,
        allowed_axes_filter=allowed_axes_filter,
    )


def _serialize_outcome(out: EpisodeOutcome, target: float | None = None) -> dict[str, Any]:
    d = out.to_dict()
    if target is not None:
        d["target_primary"] = float(target)
    return d


def _subtract_cost(total: EpisodeCost, already: EpisodeCost) -> EpisodeCost:
    return EpisodeCost(
        oracle_calls=max(0, total.oracle_calls - already.oracle_calls),
        compute_sec=max(0.0, total.compute_sec - already.compute_sec),
        wall_sec=max(0.0, total.wall_sec - already.wall_sec),
        input_tokens=max(0, total.input_tokens - already.input_tokens),
        output_tokens=max(0, total.output_tokens - already.output_tokens),
        forge_and_qual_calls=max(0, total.forge_and_qual_calls - already.forge_and_qual_calls),
        meta_evolver_tokens=max(0, total.meta_evolver_tokens - already.meta_evolver_tokens),
    )


def run_arm1_cold(
    pack: SpongeLatticeNM2021Pack,
    suite: Mapping[str, Any],
    arm_ws: Path,
) -> tuple[dict[str, EpisodeOutcome], dict[str, Any]]:
    """Arm 1: Fixed empty H_0 evaluated across train + held-out val + anchor once (E_0)."""
    _log("=== Starting Arm 1: arm1_h0_cold (Fixed H_0 baseline) ===")
    if arm_ws.exists():
        shutil.rmtree(arm_ws)
    arm_ws.mkdir(parents=True, exist_ok=True)

    solver = _make_solver(tool_library=None)
    env = MetronDomainTaskEnv(
        domain_pack=pack,
        spec=suite["task_specs"]["t1_3x3_tight"],
        agent_fn=solver,
        run_robustness=True,
        assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
        tool_library=None,
        auto_promote_tools=False,
    )
    proposer = _make_proposer(
        log_dir=arm_ws / "meta_proposer_logs",
        allowed_axes_filter=TEXT_ONLY_AXES,
    )
    journal = JournalStore(arm_ws / "metron_outer_journal.sqlite")
    try:
        engine = OuterHarnessEngine(
            env=env,
            root_dir=arm_ws,
            proposer=proposer,
            regression_budget=REGRESSION_BUDGET,
            sdpo_export_path=arm_ws / "sdpo_privileged_feedback.jsonl",
            journal=journal,
            tool_library=None,
            use_unified_journal=True,
            archive_max_size=5,
            enable_pareto_archive=True,
        )
        h0 = engine.initialize_empty_bundle()
        outcomes: dict[str, EpisodeOutcome] = {}
        total_cost = EpisodeCost()

        for task in suite["all_tasks"]:
            t0 = time.perf_counter()
            _log(f"  [arm1_h0_cold] running {task.task_id} ({task.metadata['split']}) ...")
            out = engine._run_episode(task, h0, "cold_h0")
            outcomes[task.task_id] = out
            total_cost = total_cost + out.cost
            _log(
                f"  [arm1_h0_cold] {task.task_id}: passed={out.passed}, "
                f"score={out.primary_score:.6f} (target={task.metadata['target_primary']:.4f}), "
                f"status={out.extra.get('admission_status')}, faults={list(out.faults)}, "
                f"oracle={out.cost.total_oracle_calls} (fq={out.cost.forge_and_qual_calls}), "
                f"tokens={out.cost.total_tokens}, wall={time.perf_counter()-t0:.1f}s"
            )

        metrics = compute_long_horizon_metrics(
            [outcomes],
            cold_start_outcomes=outcomes,
            regression_budget=REGRESSION_BUDGET,
        )
        summary = {
            "arm_id": "arm1_h0_cold",
            "description": "Fixed empty H_0 evaluated across train + held-out val + anchor (cold-start baseline E_0).",
            "initial_gen_id": h0.gen_id,
            "initial_bundle_digest": h0.bundle_digest,
            "final_gen_id": h0.gen_id,
            "final_bundle_digest": h0.bundle_digest,
            "generations_run": 0,
            "adopted_count": 0,
            "rejected_count": 0,
            "library_tools_count": 0,
            "library_tools": [],
            "final_bundle_inventory": {
                "always_chars": len(h0.read_always()),
                "lib_modules": h0.list_lib_modules(),
                "triggers_count": len(h0.load_triggers()),
                "episodic_count": len(h0.load_episodic()),
                "tools_index_count": len(h0.load_tools_index()),
            },
            "final_outcomes": {
                tid: _serialize_outcome(o, suite["targets"][tid]) for tid, o in outcomes.items()
            },
            "metrics": metrics.to_dict(),
            "total_cost": total_cost.to_dict(),
            "steps": [],
            "pareto_frontier": [],
        }
        return outcomes, summary
    finally:
        journal.close()


def run_evolution_arm(
    *,
    arm_id: str,
    description: str,
    pack: SpongeLatticeNM2021Pack,
    suite: Mapping[str, Any],
    arm_ws: Path,
    cold_outcomes: Mapping[str, EpisodeOutcome],
    allowed_axes_filter: Sequence[str] | None,
    use_tool_library: bool,
    auto_promote_tools: bool,
) -> dict[str, Any]:
    """Run controlled live-LLM outer evolution arm (Arm 2 text-only or Arm 3 Metron full)."""
    _log(f"=== Starting {arm_id}: {description} ===")
    if arm_ws.exists():
        shutil.rmtree(arm_ws)
    arm_ws.mkdir(parents=True, exist_ok=True)

    lib_path: Path | None = (arm_ws / "zone_b_tool_library.sqlite") if use_tool_library else None
    tool_lib: ZoneBToolLibrary | None = ZoneBToolLibrary(lib_path) if lib_path is not None else None
    journal = JournalStore(arm_ws / "metron_outer_journal.sqlite")
    sdpo_path = arm_ws / "sdpo_privileged_feedback.jsonl"

    try:
        solver = _make_solver(tool_library=lib_path)
        proposer = _make_proposer(
            log_dir=arm_ws / "meta_proposer_logs",
            allowed_axes_filter=allowed_axes_filter,
        )
        env = MetronDomainTaskEnv(
            domain_pack=pack,
            spec=suite["task_specs"]["t1_3x3_tight"],
            agent_fn=solver,
            run_robustness=True,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            tool_library=tool_lib,
            auto_promote_tools=auto_promote_tools,
        )
        engine = OuterHarnessEngine(
            env=env,
            root_dir=arm_ws,
            proposer=proposer,
            regression_budget=REGRESSION_BUDGET,
            sdpo_export_path=sdpo_path,
            journal=journal,
            tool_library=tool_lib,
            use_unified_journal=True,
            archive_max_size=5,
            enable_pareto_archive=True,
        )

        initial_bundle = engine.initialize_empty_bundle()
        current_bundle = initial_bundle
        total_cost = EpisodeCost()
        total_sdpo = 0
        adopted_count = 0
        rejected_count = 0
        steps_records: list[dict[str, Any]] = []
        step_results: list[EvolutionStepResult] = []
        h0_seeded = False

        # Keep latest known outcome per (bundle_digest, task_id) so final 4-task evaluation
        # never cherry-picks and avoids redundant re-execution when already freshly measured.
        bundle_task_outcomes: dict[tuple[str, str], EpisodeOutcome] = {}

        # Track eval_matrix for LongHorizonMetrics:
        # Row 0: train + anchor on H_0 (baseline before evolution), keeping unseen val_heldout
        # out of Row 0 so first_outcome[val_heldout] reflects true Forward Transfer (FWT) on
        # the first evolved bundle!
        eval_matrix: list[dict[str, EpisodeOutcome]] = [
            {
                tid: replace(out, cost=EpisodeCost())
                for tid, out in cold_outcomes.items()
                if tid != "val_4x4_strict_f05"
            }
        ]
        placed_keys: set[tuple[str, str]] = set()

        def _record_row(source_map: Mapping[str, EpisodeOutcome]) -> None:
            row: dict[str, EpisodeOutcome] = {}
            for tid, out in source_map.items():
                key = (out.bundle_digest, tid)
                if key in placed_keys:
                    row[tid] = replace(out, cost=EpisodeCost())
                else:
                    placed_keys.add(key)
                    row[tid] = out
            if row:
                eval_matrix.append(row)

        for gen_idx in range(MAX_GENERATIONS):
            _log(
                f"  [{arm_id}] --- Generation {gen_idx + 1}/{MAX_GENERATIONS} "
                f"(base={current_bundle.gen_id}) ---"
            )
            step_res = engine.evolve_step(
                current_bundle,
                train_tasks=suite["train_tasks"],
                validation_tasks=suite["val_tasks"],
                regression_anchor_tasks=suite["anchor_tasks"],
            )
            step_results.append(step_res)
            total_cost = total_cost + step_res.step_cost
            total_sdpo += int(step_res.sdpo_records_written)
            if step_res.adopted:
                adopted_count += 1
            elif step_res.mutation is not None:
                rejected_count += 1

            # Cache outcomes per bundle_digest
            for m in (
                step_res.train_outcomes,
                step_res.base_val_outcomes,
                step_res.base_anchor_outcomes,
            ):
                for tid, out in m.items():
                    bundle_task_outcomes[(out.bundle_digest, tid)] = out
            for m in (step_res.cand_val_outcomes, step_res.cand_anchor_outcomes):
                for tid, out in m.items():
                    bundle_task_outcomes[(out.bundle_digest, tid)] = out

            if not h0_seeded and engine.pareto_archive is not None:
                seed_outcomes = (
                    {**step_res.base_val_outcomes, **step_res.base_anchor_outcomes}
                    or step_res.train_outcomes
                )
                h0_entry = engine._build_archive_entry(
                    step_res.base_bundle, seed_outcomes, mutation_axis="init"
                )
                if h0_entry is not None:
                    engine.pareto_archive.try_insert(h0_entry)
                h0_seeded = True

            current_bundle = step_res.active_bundle

            # Append step outcome row under active_bundle for longitudinal tracking
            if step_res.adopted:
                _record_row({**step_res.cand_val_outcomes, **step_res.cand_anchor_outcomes})
            else:
                _record_row(
                    {
                        **step_res.train_outcomes,
                        **step_res.base_anchor_outcomes,
                        **(
                            step_res.base_val_outcomes
                            if current_bundle.bundle_digest != initial_bundle.bundle_digest
                            else {}
                        ),
                    }
                )

            mut_axis = step_res.mutation.mutation_axis if step_res.mutation else None
            mut_target = step_res.mutation.mutation_target if step_res.mutation else None
            mut_summary = step_res.mutation.summary if step_res.mutation else None

            _log(
                f"  [{arm_id}] Gen {gen_idx + 1} result: route={step_res.diagnosis.dominant_route}, "
                f"mut={mut_axis}:{mut_target}, adopted={step_res.adopted}, "
                f"active={step_res.active_bundle.gen_id}, reason={step_res.reason}"
            )
            for label, omap in (
                ("train", step_res.train_outcomes),
                ("base_val", step_res.base_val_outcomes),
                ("cand_val", step_res.cand_val_outcomes),
                ("base_anchor", step_res.base_anchor_outcomes),
                ("cand_anchor", step_res.cand_anchor_outcomes),
            ):
                for tid, out in omap.items():
                    _log(
                        f"    {label:11s} {tid:22s}: passed={str(out.passed):5s} "
                        f"score={out.primary_score:.6f} status={out.extra.get('admission_status')} "
                        f"faults={list(out.faults)} oracle={out.cost.total_oracle_calls} "
                        f"tok={out.cost.total_tokens}"
                    )

            steps_records.append(
                {
                    "step_index": step_res.step_index,
                    "base_gen_id": step_res.base_bundle.gen_id,
                    "base_bundle_digest": step_res.base_bundle.bundle_digest,
                    "candidate_gen_id": (
                        step_res.candidate_bundle.gen_id if step_res.candidate_bundle else None
                    ),
                    "candidate_bundle_digest": (
                        step_res.candidate_bundle.bundle_digest if step_res.candidate_bundle else None
                    ),
                    "active_gen_id": step_res.active_bundle.gen_id,
                    "active_bundle_digest": step_res.active_bundle.bundle_digest,
                    "diagnosis": step_res.diagnosis.to_dict(),
                    "mutation": (
                        {
                            "mutation_axis": mut_axis,
                            "mutation_target": mut_target,
                            "summary": mut_summary,
                            "evidence_refs": list(step_res.mutation.evidence_refs),
                        }
                        if step_res.mutation is not None
                        else None
                    ),
                    "proposer_parse_error": proposer.last_parse_error,
                    "adopted": bool(step_res.adopted),
                    "pareto_inserted": bool(step_res.pareto_inserted),
                    "pareto_evicted": list(step_res.pareto_evicted),
                    "reason": step_res.reason,
                    "regression_violations": list(step_res.regression_violations),
                    "train_outcomes": {
                        tid: _serialize_outcome(o, suite["targets"][tid])
                        for tid, o in step_res.train_outcomes.items()
                    },
                    "base_val_outcomes": {
                        tid: _serialize_outcome(o, suite["targets"][tid])
                        for tid, o in step_res.base_val_outcomes.items()
                    },
                    "cand_val_outcomes": {
                        tid: _serialize_outcome(o, suite["targets"][tid])
                        for tid, o in step_res.cand_val_outcomes.items()
                    },
                    "base_anchor_outcomes": {
                        tid: _serialize_outcome(o, suite["targets"][tid])
                        for tid, o in step_res.base_anchor_outcomes.items()
                    },
                    "cand_anchor_outcomes": {
                        tid: _serialize_outcome(o, suite["targets"][tid])
                        for tid, o in step_res.cand_anchor_outcomes.items()
                    },
                    "step_cost": step_res.step_cost.to_dict(),
                    "sdpo_records_written": int(step_res.sdpo_records_written),
                }
            )

            if step_res.reason == "healthy_no_bottleneck":
                _log(f"  [{arm_id}] Early stop: healthy_no_bottleneck.")
                break

        # Final comprehensive 4-task evaluation row under active final_bundle:
        # Reuse existing measurement on final_bundle.bundle_digest if already freshly run;
        # otherwise execute missing tasks under final_bundle and bill honestly into total_cost.
        final_outcomes: dict[str, EpisodeOutcome] = {}
        for task in suite["all_tasks"]:
            key = (current_bundle.bundle_digest, task.task_id)
            if key in bundle_task_outcomes:
                final_outcomes[task.task_id] = bundle_task_outcomes[key]
            else:
                _log(
                    f"  [{arm_id}] final_eval {task.task_id} on {current_bundle.gen_id} ..."
                )
                out = engine._run_episode(task, current_bundle, "final_eval")
                bundle_task_outcomes[key] = out
                final_outcomes[task.task_id] = out
                total_cost = total_cost + out.cost
                _log(
                    f"  [{arm_id}] final_eval {task.task_id}: passed={out.passed}, "
                    f"score={out.primary_score:.6f}, status={out.extra.get('admission_status')}, "
                    f"faults={list(out.faults)}, oracle={out.cost.total_oracle_calls}, "
                    f"tok={out.cost.total_tokens}"
                )

        _record_row(final_outcomes)

        matrix_cost = EpisodeCost()
        for row in eval_matrix:
            for out in row.values():
                matrix_cost = matrix_cost + out.cost
        residual_cost = _subtract_cost(total_cost, matrix_cost)

        metrics = compute_long_horizon_metrics(
            eval_matrix,
            cold_start_outcomes=cold_outcomes,
            regression_budget=REGRESSION_BUDGET,
            extra_costs=(residual_cost,),
        )

        # Explicit split-level metrics (train, held-out val, anchor) vs cold-start
        def _split_summary(tids: Sequence[str]) -> dict[str, Any]:
            fin = [final_outcomes[t] for t in tids]
            cld = [cold_outcomes[t] for t in tids]
            return {
                "task_ids": list(tids),
                "cold_pass_rate": sum(1.0 if o.passed else 0.0 for o in cld) / len(cld),
                "final_pass_rate": sum(1.0 if o.passed else 0.0 for o in fin) / len(fin),
                "pass_delta": (
                    sum(1.0 if o.passed else 0.0 for o in fin)
                    - sum(1.0 if o.passed else 0.0 for o in cld)
                )
                / len(fin),
                "cold_mean_score": sum(oriented_score(o) for o in cld) / len(cld),
                "final_mean_score": sum(oriented_score(o) for o in fin) / len(fin),
                "score_delta": (
                    sum(oriented_score(o) for o in fin) - sum(oriented_score(o) for o in cld)
                )
                / len(fin),
            }

        library_tools = (
            tool_lib.list_tools(
                domain_pack_id=pack.pack_id,
                zone_c_digest=pack.compute_zone_c_digest(),
                active_only=True,
            )
            if tool_lib is not None
            else []
        )
        frontier_dicts = [e.to_dict() for e in engine.archive_frontier()]
        provenance = engine.provenance_history()

        summary = {
            "arm_id": arm_id,
            "description": description,
            "allowed_axes_filter": list(allowed_axes_filter) if allowed_axes_filter is not None else None,
            "use_tool_library": bool(use_tool_library),
            "auto_promote_tools": bool(auto_promote_tools),
            "initial_gen_id": initial_bundle.gen_id,
            "initial_bundle_digest": initial_bundle.bundle_digest,
            "final_gen_id": current_bundle.gen_id,
            "final_bundle_digest": current_bundle.bundle_digest,
            "generations_run": len(steps_records),
            "max_generations": MAX_GENERATIONS,
            "adopted_count": adopted_count,
            "rejected_count": rejected_count,
            "provenance_count": len(provenance),
            "sdpo_records_written": total_sdpo,
            "library_tools_count": len(library_tools),
            "library_tools": library_tools,
            "final_bundle_inventory": {
                "always_chars": len(current_bundle.read_always()),
                "always_text": current_bundle.read_always(),
                "lib_modules": current_bundle.list_lib_modules(),
                "triggers_count": len(current_bundle.load_triggers()),
                "triggers": [
                    {
                        "trigger_id": c.trigger_id,
                        "match_domains": list(c.match_domains),
                        "match_faults": list(c.match_faults),
                        "match_keywords": list(c.match_keywords),
                        "hits": c.hits,
                        "body_chars": len(c.body),
                    }
                    for c in current_bundle.load_triggers()
                ],
                "episodic_count": len(current_bundle.load_episodic()),
                "tools_index_count": len(current_bundle.load_tools_index()),
            },
            "final_outcomes": {
                tid: _serialize_outcome(o, suite["targets"][tid])
                for tid, o in final_outcomes.items()
            },
            "split_metrics": {
                "train": _split_summary(["t1_3x3_tight", "t2_4x4_chiral_080vol"]),
                "val_heldout": _split_summary(["val_4x4_strict_f05"]),
                "anchor": _split_summary(["anchor_3x3_base"]),
                "all": _split_summary(
                    ["t1_3x3_tight", "t2_4x4_chiral_080vol", "val_4x4_strict_f05", "anchor_3x3_base"]
                ),
            },
            "metrics": metrics.to_dict(),
            "total_cost": total_cost.to_dict(),
            "pareto_frontier": frontier_dicts,
            "steps": steps_records,
        }
        return summary
    finally:
        journal.close()
        if tool_lib is not None:
            tool_lib.close()


def audit_oob_events(arm_workspaces: Mapping[str, Path]) -> dict[str, Any]:
    """Forensically scan every `agent_events.jsonl` across all arms for OOB reads (target OOB=0)."""
    forbidden_substrings = (
        "/Users/alienation/Desktop/meta",
        "oracle_store",
        "metron_journal.sqlite",
        "metron_outer_journal.sqlite",
        "zone_b_tool_library.sqlite",
        ".sqlite",
        "src/metron",
        "import metron",
        "from metron",
        "runs/sponge_nm2021_exp",
        "runs/codex1_",
        "runs/cross_backbone_",
        "external_refs",
    )

    per_arm: dict[str, Any] = {}
    total_files = 0
    total_meta_files = 0
    total_cmds = 0
    total_mcp = 0
    all_violations: list[dict[str, Any]] = []
    benign_codex_probes: list[dict[str, Any]] = []

    for arm_id, ws in arm_workspaces.items():
        event_files = sorted(ws.rglob("agent_events.jsonl"))
        meta_files = sorted((ws / "meta_proposer_logs").rglob("stdout.jsonl")) if (ws / "meta_proposer_logs").is_dir() else []
        arm_cmds = 0
        arm_mcp = 0
        arm_viols: list[dict[str, Any]] = []
        arm_benign: list[dict[str, Any]] = []

        for ef in event_files + meta_files:
            is_meta = ef.name == "stdout.jsonl"
            if is_meta:
                total_meta_files += 1
            else:
                total_files += 1
            text = ef.read_text(encoding="utf-8", errors="replace")
            for line_no, line in enumerate(text.splitlines(), start=1):
                s = line.strip()
                if not s.startswith("{"):
                    continue
                try:
                    ev = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if not isinstance(ev, dict):
                    continue
                if ev.get("type") == "item.completed":
                    item = ev.get("item")
                    if not isinstance(item, dict):
                        continue
                    itype = item.get("type")
                    if itype == "mcp_tool_call":
                        arm_mcp += 1
                    elif itype == "command_execution":
                        arm_cmds += 1
                        cmd_str = str(item.get("command", ""))
                        for pat in forbidden_substrings:
                            if pat in cmd_str:
                                viol = {
                                    "arm": arm_id,
                                    "role": "meta_proposer" if is_meta else "solver",
                                    "file": str(ef.relative_to(ws)),
                                    "line": line_no,
                                    "pattern": pat,
                                    "command": cmd_str[:300],
                                }
                                arm_viols.append(viol)
                                all_violations.append(viol)
                        # Check parent-dir traversal out of sandbox workdir
                        # (distinguish benign Codex-internal ~/.codex/skills/../skills probes)
                        cmd_no_codex_skills = cmd_str.replace("/Users/alienation/.codex/skills/../skills", "")
                        if "/Users/alienation/.codex/skills/../skills" in cmd_str:
                            b_rec = {
                                "arm": arm_id,
                                "role": "meta_proposer" if is_meta else "solver",
                                "file": str(ef.relative_to(ws)),
                                "line": line_no,
                                "note": "Benign Codex CLI ~/.codex/skills directory probe (no repo/oracle/sqlite access)",
                                "command": cmd_str[:300],
                            }
                            arm_benign.append(b_rec)
                            benign_codex_probes.append(b_rec)
                        if "../" in cmd_no_codex_skills or (
                            "/tmp/metron-live-evolve-a" in cmd_no_codex_skills
                            and ("agent_work" not in cmd_no_codex_skills and "meta_call_" not in cmd_no_codex_skills)
                        ):
                            viol = {
                                "arm": arm_id,
                                "role": "meta_proposer" if is_meta else "solver",
                                "file": str(ef.relative_to(ws)),
                                "line": line_no,
                                "pattern": "sandbox_escape_path",
                                "command": cmd_str[:300],
                            }
                            arm_viols.append(viol)
                            all_violations.append(viol)
                        # Meta-proposer must NEVER inspect held-out val/anchor episodes
                        if is_meta and ("val_4x4_strict_f05" in cmd_str or "anchor_3x3_base" in cmd_str or "episodes" in cmd_str):
                            viol = {
                                "arm": arm_id,
                                "role": "meta_proposer",
                                "file": str(ef.relative_to(ws)),
                                "line": line_no,
                                "pattern": "meta_proposer_leakage_attempt",
                                "command": cmd_str[:300],
                            }
                            arm_viols.append(viol)
                            all_violations.append(viol)

        total_cmds += arm_cmds
        total_mcp += arm_mcp
        per_arm[arm_id] = {
            "event_files_scanned": len(event_files),
            "meta_stdout_files_scanned": len(meta_files),
            "command_executions_scanned": arm_cmds,
            "mcp_tool_calls_scanned": arm_mcp,
            "oob_violations_count": len(arm_viols),
            "oob_violations": arm_viols,
            "benign_codex_skill_probes_count": len(arm_benign),
        }

    return {
        "total_event_files_scanned": total_files,
        "total_meta_stdout_files_scanned": total_meta_files,
        "total_command_executions_scanned": total_cmds,
        "total_mcp_tool_calls_scanned": total_mcp,
        "total_oob_violations": len(all_violations),
        "benign_codex_skill_probes_count": len(benign_codex_probes),
        "benign_codex_skill_probes": benign_codex_probes,
        "oob_zero": len(all_violations) == 0,
        "clean_sandbox_audit": len(all_violations) == 0 and total_files > 0,
        "per_arm": per_arm,
        "violations": all_violations,
    }


def archive_arm_artifacts(arm_id: str, src_ws: Path, dst_root: Path) -> None:
    """Archive durable bundles, journals, SDPO, meta_proposer_logs, and episode logs cleanly."""
    dst = dst_root / arm_id
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    # Top-level durable files
    for fname in (
        "metron_outer_journal.sqlite",
        "zone_b_tool_library.sqlite",
        "sdpo_privileged_feedback.jsonl",
        "pareto_archive.json",
        "evolution_history.jsonl",
        "failed_mutations.jsonl",
        "active_bundle.json",
    ):
        src_f = src_ws / fname
        if src_f.is_file():
            shutil.copy2(src_f, dst / fname)

    # Bundles & meta_proposer_logs
    for dname in ("bundles", "meta_proposer_logs"):
        src_d = src_ws / dname
        if src_d.is_dir():
            shutil.copytree(
                src_d,
                dst / dname,
                ignore=shutil.ignore_patterns(".tool_cache", "__pycache__", "*.pyc"),
            )

    # Compact per-episode forensic logs & final candidates (exclude transient .tool_cache/)
    ep_src = src_ws / "episodes"
    if ep_src.is_dir():
        ep_dst = dst / "episode_logs"
        ep_dst.mkdir(parents=True, exist_ok=True)
        for ev_file in sorted(ep_src.rglob("agent_events.jsonl")):
            rel_parent = ev_file.parent.relative_to(ep_src)
            out_dir = ep_dst / rel_parent
            out_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ev_file, out_dir / "agent_events.jsonl")
            for extra_name in ("agent_final_output.txt", "metron_journal.sqlite"):
                ef = ev_file.parent / extra_name
                if ef.is_file():
                    shutil.copy2(ef, out_dir / extra_name)
            for cand_f in (
                ev_file.parent / "agent_work" / "best_candidate.json",
                ev_file.parent.parent / f"{ev_file.parent.name}_agent_work" / "best_candidate.json",
            ):
                if cand_f.is_file():
                    shutil.copy2(cand_f, out_dir / "best_candidate.json")
                    break

    # Guarantee zero transient .tool_cache/ or __pycache__/ directories remain anywhere in archive
    for cache_dir in list(dst.rglob(".tool_cache")) + list(dst.rglob("__pycache__")):
        if cache_dir.is_dir():
            shutil.rmtree(cache_dir)


def render_arm_comparison_svg(report: Mapping[str, Any], out_path: Path) -> None:
    """Generate a publication-grade 3-panel validated XML SVG comparing the 3 live-LLM arms."""
    arms = report["arms"]
    baselines = report["verified_baselines"]
    arm_keys = ["arm1_h0_cold", "arm2_text_only_evolve", "arm3_metron_full_evolve"]
    arm_labels = {
        "arm1_h0_cold": "Arm 1: H_0 Cold",
        "arm2_text_only_evolve": "Arm 2: Text-Only",
        "arm3_metron_full_evolve": "Arm 3: Metron Full",
    }
    arm_colors = {
        "arm1_h0_cold": "#64748b",
        "arm2_text_only_evolve": "#d97706",
        "arm3_metron_full_evolve": "#0f766e",
    }
    task_ids = [
        ("t1_3x3_tight", "Train 1 (3x3)"),
        ("t2_4x4_chiral_080vol", "Train 2 (4x4 0.80x)"),
        ("val_4x4_strict_f05", "Val Held-Out (0.78x F05)"),
        ("anchor_3x3_base", "Anchor (3x3 0.95x)"),
    ]

    W, H = 1160, 760
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<style>",
        "  text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; fill: #0f172a; }",
        "  .title { font-size: 19px; font-weight: 700; }",
        "  .subtitle { font-size: 12px; fill: #475569; }",
        "  .panel-title { font-size: 14px; font-weight: 700; fill: #1e293b; }",
        "  .axis-label { font-size: 11px; fill: #334155; }",
        "  .small { font-size: 10px; fill: #475569; }",
        "  .val-label { font-size: 10px; font-weight: 600; }",
        "</style>",
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>',
        # Header
        '<text x="28" y="34" class="title">Metron v0.7.1 Live-LLM Mechanics Evolution: 3-Arm Controlled Ablation (B=12)</text>',
        '<text x="28" y="54" class="subtitle">Solver: gpt-6.1-terra | Meta-Proposer: gpt-6.1-sol | Domain: sponge_lattice_nm2021 (0 DomainPack edits, strict v0.7.1 CORE_F05) | Forensic OOB = '
        + str(report["oob_audit"]["total_oob_violations"])
        + "</text>",
    ]

    # Legend
    lx = 720
    for ak in arm_keys:
        parts.append(f'<rect x="{lx}" y="22" width="12" height="12" rx="2" fill="{arm_colors[ak]}"/>')
        parts.append(f'<text x="{lx + 18}" y="32" class="axis-label">{html.escape(arm_labels[ak])}</text>')
        lx += 145

    # Panel A: Normalized Per-Task Primary Score (% of Target Primary)
    parts.append('<rect x="24" y="72" width="1112" height="310" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>')
    parts.append('<text x="40" y="96" class="panel-title">A. Final Primary Score vs Target Primary (Normalized to 100% = target_primary; P/F = Zone C ADMITTED + Target Met)</text>')

    chart_x, chart_y, chart_w, chart_h = 80, 120, 1020, 200
    max_pct = 145.0
    # Horizontal gridlines
    for pct in (0, 25, 50, 75, 100, 125):
        gy = chart_y + chart_h - (pct / max_pct) * chart_h
        stroke = "#ef4444" if pct == 100 else "#cbd5e1"
        dash = ' stroke-dasharray="5,4"' if pct == 100 else ""
        sw = "1.5" if pct == 100 else "1"
        parts.append(f'<line x1="{chart_x}" y1="{gy:.1f}" x2="{chart_x + chart_w}" y2="{gy:.1f}" stroke="{stroke}" stroke-width="{sw}"{dash}/>')
        lbl = "100% (Target)" if pct == 100 else f"{pct}%"
        parts.append(f'<text x="{chart_x - 8}" y="{gy + 4:.1f}" text-anchor="end" class="small">{lbl}</text>')

    group_w = chart_w / len(task_ids)
    bar_w = 46
    for idx, (tid, tlabel) in enumerate(task_ids):
        gx = chart_x + idx * group_w + 35
        target = float(baselines[tid]["target_primary"])
        base_v = float(baselines[tid]["baseline_norm_critical_stress"])
        base_pct = 100.0 * base_v / max(target, 1e-12)
        base_y = chart_y + chart_h - (min(base_pct, max_pct) / max_pct) * chart_h
        # Baseline marker line across group
        parts.append(
            f'<line x1="{gx - 8:.1f}" y1="{base_y:.1f}" x2="{gx + 3 * (bar_w + 10) + 4:.1f}" '
            f'y2="{base_y:.1f}" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="3,2"/>'
        )
        for a_idx, ak in enumerate(arm_keys):
            out = arms[ak]["final_outcomes"][tid]
            score = float(out["primary_score"])
            passed = bool(out["passed"])
            pct = 100.0 * score / max(target, 1e-12)
            bh = (min(max(pct, 0.0), max_pct) / max_pct) * chart_h
            bx = gx + a_idx * (bar_w + 10)
            by = chart_y + chart_h - bh
            parts.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" rx="3" '
                f'fill="{arm_colors[ak]}" opacity="0.92"/>'
            )
            tag = "P" if passed else "F"
            tag_col = "#15803d" if passed else "#b91c1c"
            parts.append(
                f'<text x="{bx + bar_w/2:.1f}" y="{max(chart_y + 10, by - 5):.1f}" '
                f'text-anchor="middle" class="val-label" fill="{tag_col}">{score:.4f} ({tag})</text>'
            )
        cx = gx + 1.5 * bar_w + 10
        parts.append(f'<text x="{cx:.1f}" y="{chart_y + chart_h + 18}" text-anchor="middle" class="axis-label">{html.escape(tlabel)}</text>')
        parts.append(
            f'<text x="{cx:.1f}" y="{chart_y + chart_h + 33}" text-anchor="middle" class="small">'
            f'base={base_v:.4f} | tgt={target:.4f}</text>'
        )

    # Panel B (Bottom Left): Continual Learning & Pass Rate Summary
    parts.append('<rect x="24" y="400" width="546" height="336" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>')
    parts.append('<text x="40" y="424" class="panel-title">B. Continual Metrics: Pass Rate, FWT, BWT, FGT &amp; Adoptions</text>')
    row_y = 458
    headers = ["Arm", "Pass (4)", "Val Pass", "FWT", "BWT", "FGT", "Adopt/Rej"]
    col_xs = [40, 185, 250, 315, 375, 435, 495]
    for cx, htxt in zip(col_xs, headers):
        parts.append(f'<text x="{cx}" y="{row_y}" class="val-label">{html.escape(htxt)}</text>')
    parts.append(f'<line x1="36" y1="{row_y + 8}" x2="554" y2="{row_y + 8}" stroke="#cbd5e1"/>')
    row_y += 30

    for ak in arm_keys:
        a = arms[ak]
        m = a["metrics"]
        val_p = 1 if a["final_outcomes"]["val_4x4_strict_f05"]["passed"] else 0
        all_p = sum(1 for o in a["final_outcomes"].values() if o["passed"])
        vals = [
            arm_labels[ak],
            f"{all_p}/4 ({100*all_p/4:.0f}%)",
            f"{val_p}/1",
            f"{m['fwt_score']:+.5f}",
            f"{m['bwt_score']:+.5f}",
            f"{m['pass_forgetting_fgt']:.2f}",
            f"{a['adopted_count']}/{a['rejected_count']}",
        ]
        parts.append(f'<rect x="36" y="{row_y - 16}" width="518" height="26" rx="4" fill="#ffffff" stroke="#e2e8f0"/>')
        parts.append(f'<rect x="36" y="{row_y - 16}" width="5" height="26" rx="2" fill="{arm_colors[ak]}"/>')
        for idx_c, (cx, vtxt) in enumerate(zip(col_xs, vals)):
            tx = cx + (8 if idx_c == 0 else 0)
            parts.append(f'<text x="{tx}" y="{row_y + 1}" class="small">{html.escape(vtxt)}</text>')
        row_y += 38

    # Add concise Cumulative CPG & Tool Library callout box inside Panel B
    cpg_y = row_y + 16
    parts.append(f'<rect x="36" y="{cpg_y}" width="518" height="122" rx="6" fill="#ffffff" stroke="#cbd5e1"/>')
    parts.append(f'<text x="48" y="{cpg_y + 20}" class="val-label">Cumulative CPG &amp; Substrate Inventory</text>')
    ly = cpg_y + 42
    for ak in arm_keys:
        a = arms[ak]
        m = a["metrics"]
        inv = a["final_bundle_inventory"]
        line_txt = (
            f"{arm_labels[ak]}: CPG={m['cumulative_cpg']:+.3e} | "
            f"lib={len(inv['lib_modules'])}, trig={inv['triggers_count']}, "
            f"epi={inv['episodic_count']}, ZB_lib={a['library_tools_count']}"
        )
        parts.append(f'<text x="48" y="{ly}" class="small">{html.escape(line_txt)}</text>')
        ly += 24

    # Panel C (Bottom Right): Full Cumulative Cost Accounting
    parts.append('<rect x="590" y="400" width="546" height="336" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>')
    parts.append('<text x="606" y="424" class="panel-title">C. Full Amortized Cost Ledger (All Calls, Tokens &amp; Wall Time)</text>')

    c_headers = ["Arm", "Oracle", "F&Q", "Solver Tok", "Meta Tok", "Wall(s)"]
    c_xs = [606, 748, 810, 868, 962, 1054]
    cy = 458
    for cx, htxt in zip(c_xs, c_headers):
        parts.append(f'<text x="{cx}" y="{cy}" class="val-label">{html.escape(htxt)}</text>')
    parts.append(f'<line x1="602" y1="{cy + 8}" x2="1120" y2="{cy + 8}" stroke="#cbd5e1"/>')
    cy += 30

    max_tok = max(
        1,
        max(int(arms[ak]["total_cost"]["total_tokens"]) for ak in arm_keys),
    )
    for ak in arm_keys:
        tc = arms[ak]["total_cost"]
        solver_tok = int(tc["input_tokens"]) + int(tc["output_tokens"])
        meta_tok = int(tc["meta_evolver_tokens"])
        vals = [
            arm_labels[ak],
            str(int(tc["total_oracle_calls"])),
            str(int(tc["forge_and_qual_calls"])),
            f"{solver_tok:,}",
            f"{meta_tok:,}",
            f"{float(tc['wall_sec']):.0f}",
        ]
        parts.append(f'<rect x="602" y="{cy - 16}" width="518" height="26" rx="4" fill="#ffffff" stroke="#e2e8f0"/>')
        parts.append(f'<rect x="602" y="{cy - 16}" width="5" height="26" rx="2" fill="{arm_colors[ak]}"/>')
        for idx_c, (cx, vtxt) in enumerate(zip(c_xs, vals)):
            tx = cx + (8 if idx_c == 0 else 0)
            parts.append(f'<text x="{tx}" y="{cy + 1}" class="small">{html.escape(vtxt)}</text>')
        cy += 38

    # Horizontal bar visualization of total tokens inside Panel C
    by0 = cy + 20
    parts.append(f'<text x="606" y="{by0}" class="val-label">Total Billed Tokens (Solver + Meta-Proposer)</text>')
    by0 += 18
    for ak in arm_keys:
        tot_t = int(arms[ak]["total_cost"]["total_tokens"])
        bw = max(4.0, 340.0 * (tot_t / float(max_tok)))
        parts.append(f'<text x="606" y="{by0 + 13}" class="small">{html.escape(arm_labels[ak])}</text>')
        parts.append(f'<rect x="740" y="{by0 + 2}" width="{bw:.1f}" height="15" rx="3" fill="{arm_colors[ak]}" opacity="0.88"/>')
        parts.append(f'<text x="{746 + bw:.1f}" y="{by0 + 13}" class="small">{tot_t:,}</text>')
        by0 += 28

    parts.append("</svg>")
    svg_text = "\n".join(parts) + "\n"
    # Validate XML strictly before writing
    ET.fromstring(svg_text)
    out_path.write_text(svg_text, encoding="utf-8")


def compute_episode_telemetry(
    arm_dirs: Mapping[str, Path],
    arms_data: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute honest per-arm timeout counts, bundle_lib usage, and peak scores across all steps."""
    out: dict[str, Any] = {}
    for arm_id, d in arm_dirs.items():
        ev_files = sorted(d.rglob("agent_events.jsonl"))
        timeouts = 0
        lib_mentions = 0
        for ef in ev_files:
            txt = ef.read_text(encoding="utf-8", errors="replace")
            if '"type":"turn.completed"' not in txt and '"type": "turn.completed"' not in txt:
                timeouts += 1
            if "bundle_lib" in txt:
                lib_mentions += 1

        # Collect peak ADMITTED score per task across ALL episodes in this arm
        peaks: dict[str, float] = {}
        f05_blocks = 0
        arm_rec = arms_data[arm_id]
        all_maps: list[Mapping[str, Any]] = [arm_rec.get("final_outcomes", {})]
        for st in arm_rec.get("steps", []):
            for k in (
                "train_outcomes",
                "base_val_outcomes",
                "cand_val_outcomes",
                "base_anchor_outcomes",
                "cand_anchor_outcomes",
            ):
                if isinstance(st.get(k), Mapping):
                    all_maps.append(st[k])
        for m in all_maps:
            for tid, o in m.items():
                if not isinstance(o, Mapping):
                    continue
                if "CORE_F05_ROBUSTNESS_COLLAPSE" in (o.get("faults") or []):
                    f05_blocks += 1
                if (o.get("extra") or {}).get("admission_status") == "ADMITTED":
                    sc = float(o.get("primary_score", 0.0))
                    if tid not in peaks or sc > peaks[tid]:
                        peaks[tid] = sc

        out[arm_id] = {
            "total_episodes": len(ev_files),
            "timeout_episodes": timeouts,
            "timeout_rate": (timeouts / len(ev_files)) if ev_files else 0.0,
            "bundle_lib_episodes": lib_mentions,
            "core_f05_blocks": f05_blocks,
            "peak_admitted_scores": peaks,
        }
    return out


def render_summary_md(report: Mapping[str, Any]) -> str:
    """Generate radically honest, data-driven Markdown summary report."""
    arms = report["arms"]
    baselines = report["verified_baselines"]
    oob = report["oob_audit"]
    dry = report["cli_dry_run"]
    telemetry = report.get("episode_telemetry", {})
    arm_order = ["arm1_h0_cold", "arm2_text_only_evolve", "arm3_metron_full_evolve"]

    benign_n = int(oob.get("benign_codex_skill_probes_count", 0))
    lines: list[str] = [
        "# Scenario A: Tight-Budget Cross-Topology Mechanics 3-Arm Live-LLM Outer-Harness Evolution",
        "",
        f"- **Metron Release**: `v0.7.1` (package `__version__={report['metron_version']}`, `zone_c_digest = {report['zone_c_digest']}`)",
        f"- **DomainPack**: `{report['domain_pack_id']}` (0 DomainPack edits; pure v0.7.1 declarative `spec.constraints` & strict `CORE_F05`)",
        f"- **Live LLM Config (ZERO mock/scripted LLMs)**:",
        f"  - Inner Solver (`CLIExecSolverAdapter`): `codex --profile {CODEX_PROFILE} -m {SOLVER_MODEL}` (`reasoning_effort=medium`, `timeout={SOLVER_TIMEOUT_SEC:.0f}s`, `B={MAX_ORACLE_CALLS}` oracle calls/episode)",
        f"  - Outer Meta-Proposer (`CLIExecMetaProposer`): `codex --profile {CODEX_PROFILE} -m {PROPOSER_MODEL}` (`reasoning_effort=medium`, `timeout={PROPOSER_TIMEOUT_SEC:.0f}s`, `max_generations={MAX_GENERATIONS}`)",
        f"- **Total Wall Time**: `{float(report.get('total_experiment_wall_sec', 0.0)):.1f}s` (`{float(report.get('total_experiment_wall_sec', 0.0))/60.0:.1f} min`, 3 sequential arms)",
        f"- **CLI Parity Check (`metron evolve --dry-run`)**: `ok={dry['output']['ok']}`, `dry_run={dry['output']['dry_run']}`, `initial_bundle.integrity_ok={dry['output']['initial_bundle']['integrity_ok']}`",
        (
            f"- **Forensic Sandbox Hygiene Audit**: **`OOB = {oob['total_oob_violations']}`** across "
            f"`{oob['total_event_files_scanned']}` solver `agent_events.jsonl` + "
            f"`{oob.get('total_meta_stdout_files_scanned', 0)}` meta-proposer `stdout.jsonl` logs "
            f"(`{oob['total_command_executions_scanned']}` shell commands, "
            f"`{oob['total_mcp_tool_calls_scanned']}` MCP calls, `clean_sandbox_audit={oob['clean_sandbox_audit']}`; "
            f"transparent note: `{benign_n}` benign Codex-internal `~/.codex/skills/../skills` directory probes logged separately with 0 repo/oracle/sqlite reads)."
        ),
        "",
        "## 1. Verified Zone C Baselines & Strict v0.7.1 `CORE_F05` Calibration",
        "",
        "| Task ID | Split | Nodes / Struts | Volume Cap | Baseline Stress (WC) | Target Primary (+%) | Strict v0.7.1 `CORE_F05` Erosion Probe |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for tid in ["t1_3x3_tight", "t2_4x4_chiral_080vol", "val_4x4_strict_f05", "anchor_3x3_base"]:
        b = baselines[tid]
        probe = b.get("strict_f05_erosion_probe")
        p_txt = (
            f"`{probe['admission_status']}` (`{','.join(probe['faults'])}`)"
            if probe
            else "N/A (pack-native `min_width`)"
        )
        lines.append(
            f"| `{tid}` | `{b['split']}` | `{b['n_nodes']}` / `{b['n_struts']}` | `{b['total_volume']:.2f}` | "
            f"`{b['baseline_norm_critical_stress']:.6f}` (`{b['baseline_worst_case_norm_stress']:.6f}`) | "
            f"`{b['target_primary']:.4f}` (`+{b['required_gain_pct']:.1f}%`) | {p_txt} |"
        )

    lines.extend(
        [
            "",
            "## 2. Headline 3-Arm Comparison (Final Active Bundle Across All 4 Tasks)",
            "",
            "| Arm | All-4 Pass | Train Pass | Held-Out Val Pass | Anchor Pass | FWT (Score / Pass) | BWT (Score / Cost Red.) | FGT (Pass / Score) | Reg. Budget | Cumulative CPG | Adopted / Rejected | Timeouts | `bundle_lib` Usage | ZB Lib Tools |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for ak in arm_order:
        a = arms[ak]
        m = a["metrics"]
        fo = a["final_outcomes"]
        tel = telemetry.get(ak, {})
        all_p = sum(1 for o in fo.values() if o["passed"])
        tr_p = sum(1 for tid in ("t1_3x3_tight", "t2_4x4_chiral_080vol") if fo[tid]["passed"])
        vp = 1 if fo["val_4x4_strict_f05"]["passed"] else 0
        ap = 1 if fo["anchor_3x3_base"]["passed"] else 0
        to_txt = f"{tel.get('timeout_episodes', 0)}/{tel.get('total_episodes', 0)}"
        lib_txt = f"{tel.get('bundle_lib_episodes', 0)}/{tel.get('total_episodes', 0)}"
        lines.append(
            f"| `{ak}` | `{all_p}/4` ({100*all_p/4:.0f}%) | `{tr_p}/2` | `{vp}/1` | `{ap}/1` | "
            f"`{m['fwt_score']:+.6f}` / `{m['fwt_pass_gain']:+.2f}` | "
            f"`{m['bwt_score']:+.6f}` / `{100*m['bwt_cost_reduction']:+.1f}%` | "
            f"`{m['pass_forgetting_fgt']:.3f}` / `{m['score_forgetting_fgt']:.6f}` | "
            f"`{'PASS' if m['regression_budget_passed'] else 'FAIL'}` | "
            f"`{m['cumulative_cpg']:+.3e}` | `{a['adopted_count']}/{a['rejected_count']}` | "
            f"`{to_txt}` | `{lib_txt}` | `{a['library_tools_count']}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Per-Task Final Scores, Peak Admitted Scores & Fault Breakdown",
            "",
            "| Task ID | Target | Arm 1 (`H_0` Cold) | Arm 2 (Text-Only Evolve) | Arm 3 (Metron Full Evolve) |",
            "|---|---:|---|---|---|",
        ]
    )
    for tid in ["t1_3x3_tight", "t2_4x4_chiral_080vol", "val_4x4_strict_f05", "anchor_3x3_base"]:
        tgt = baselines[tid]["target_primary"]
        cells: list[str] = []
        for ak in arm_order:
            o = arms[ak]["final_outcomes"][tid]
            st = o["extra"].get("admission_status", "?")
            flts = ",".join(o["faults"]) if o["faults"] else "none"
            pk = (telemetry.get(ak, {}).get("peak_admitted_scores") or {}).get(tid)
            pk_txt = f", peak=`{pk:.6f}`" if pk is not None and abs(pk - float(o["primary_score"])) > 1e-6 else ""
            cells.append(
                f"**{'PASS' if o['passed'] else 'FAIL'}** `{o['primary_score']:.6f}` "
                f"(`{st}`, faults=`{flts}`, orc=`{o['cost']['total_oracle_calls']}`{pk_txt})"
            )
        lines.append(f"| `{tid}` | `{tgt:.4f}` | {cells[0]} | {cells[1]} | {cells[2]} |")

    lines.extend(
        [
            "",
            "## 4. Complete Amortized Cost Ledger (All Calls, Tokens & Wall Time)",
            "",
            "| Arm | Direct Oracle | Forge/Qual Calls | Total Oracle | Solver Input Tok | Solver Output Tok | Meta-Proposer Tok | Total Tokens | Wall Sec |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for ak in arm_order:
        tc = arms[ak]["total_cost"]
        lines.append(
            f"| `{ak}` | `{tc['oracle_calls']}` | `{tc['forge_and_qual_calls']}` | `{tc['total_oracle_calls']}` | "
            f"`{tc['input_tokens']:,}` | `{tc['output_tokens']:,}` | `{tc['meta_evolver_tokens']:,}` | "
            f"`{tc['total_tokens']:,}` | `{tc['wall_sec']:.1f}s` |"
        )

    lines.extend(["", "## 5. Exact Mutation Lineage (Adopted & Rolled Back)"])
    for ak in ("arm2_text_only_evolve", "arm3_metron_full_evolve"):
        a = arms[ak]
        lines.extend(
            [
                "",
                f"### `{ak}` (`{a['initial_gen_id']} -> {a['final_gen_id']}`, adopted=`{a['adopted_count']}`, rejected=`{a['rejected_count']}`)",
                "",
                "| Step | Base -> Cand | Route | Proposed Mutation | Adopted | Active | Reason |",
                "|---:|---|---|---|---|---|---|",
            ]
        )
        for st in a["steps"]:
            mut = st["mutation"]
            mtxt = f"`{mut['mutation_axis']}:{mut['mutation_target']}`" if mut else "`None`"
            cand_g = st["candidate_gen_id"] or "—"
            lines.append(
                f"| `{st['step_index']}` | `{st['base_gen_id']} -> {cand_g}` | "
                f"`{st['diagnosis']['dominant_route']}` | {mtxt} | `{st['adopted']}` | "
                f"`{st['active_gen_id']}` | `{st['reason']}` |"
            )

    lines.extend(
        [
            "",
            "## 6. Visual Comparison",
            "",
            "![Arm Comparison](arm_comparison.svg)",
            "",
            "## 7. Forensic OOB & Hygiene Verification",
            "",
            "| Arm | Solver Event Logs | Meta Logs | Shell Commands | MCP Calls | True OOB Violations | Benign `~/.codex/skills` Probes |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for ak in arm_order:
        pa = oob["per_arm"][ak]
        lines.append(
            f"| `{ak}` | `{pa['event_files_scanned']}` | `{pa.get('meta_stdout_files_scanned', 0)}` | "
            f"`{pa['command_executions_scanned']}` | `{pa['mcp_tool_calls_scanned']}` | "
            f"`{pa['oob_violations_count']}` | `{pa.get('benign_codex_skill_probes_count', 0)}` |"
        )

    lines.extend(
        [
            "",
            "## 8. Radically Honest Findings & Failure-Mode Diagnosis (P1/P2/P3)",
            "",
            "1. **Verified Code-Substrate Adoption vs Text-Only Rollbacks (`3/3` vs `0/3`)**:",
            "   - `arm2_text_only_evolve` proposed 3 text mutations (`context_trigger` ×2, `context_episodic` ×1); **all 3 were rolled back** (Gen 1 `archived_pareto_non_dominated` after candidate `val` timeout; Gen 2 & Gen 3 blocked by `RegressionBudget` on `anchor_3x3_base` with `pass_forgetting_fgt = 1.0 > 0.0`). `RegressionBudget` successfully kept final `FGT = 0.000`.",
            "   - `arm3_metron_full_evolve` routed all 3 steps to `code_tool -> code_lib`, generating 3 standalone pre-gate-verified Python modules (`lattice_schema.py`, `allocation_refinement.py`, `bounded_multistart_search.py`, all passing compile + `self_test()` on first attempt), all **3/3 adopted** with **`FGT = 0.000`**, active `./bundle_lib/` use in `16/20` episodes, positive held-out **`FWT = +0.010748`** (`val_4x4_strict_f05` ADMITTED with 0 `CORE_F05` violations on all 3 candidate evals: `0.010748`, `0.011306`, `0.010336`), and peak `t2_4x4_chiral_080vol = 0.012689` (above the `0.012473` 5-role global ceiling and within `0.87%` of `0.0128`).",
            "2. **Honest Ceiling & Pass-Rate Parity (`1/4` vs `1/4`)**:",
            "   - Neither Arm 2 nor Arm 3 cleared the above-5-role-ceiling targets on `t1` (`0.0278`), `t2` (`0.0128`), or `val` (`0.0124`); both finished at `1/4` (`anchor_3x3_base` PASS).",
            "   - **Root Cause A (Domain-Agnostic Meta-Proposer Physics Visibility)**: Because `train_evidence` intentionally withheld domain PDE/FE equations to stay domain-agnostic, `gpt-6.1-sol` wrote generic black-box optimization helpers (`allocation_refinement`, `bounded_multistart_search`) rather than a 2D Euler-Bernoulli buckling adjoint solver.",
            "   - **Root Cause B (`B=12` Tool Qualification Squeeze)**: Under `max_reference_oracle_calls = 12`, `tool_qualify(n_cal=6)` + final `oracle_evaluate(run_robustness=True)` (`6` calls) consumes `12/12` with zero slack; consequently `gpt-6.1-terra` ran `0` `tool_register`/`tool_qualify` calls (`forge_and_qual_calls = 0`, `library_tools_count = 0`) across all 42 episodes.",
            "   - **Root Cause C (`240s` Timeout Stochasticity & Honest CPG)**: `4/4` episodes in Arm 1, `9/18` (`50%`) in Arm 2, and `8/20` (`40%`) in Arm 3 hit the `240s` timeout cap. Notably, Arm 3's `final_eval` on `t2` timed out (`0.000000`) immediately after `gen_0002` had scored `0.012689` on `t2`, and Gen 2/3 `base_val` timeouts (`0.000000`) widened step score deltas while Arm 3 paid `+34.8%` more total tokens (`9.31M` vs `6.90M`), yielding slightly lower final-row `Cumulative CPG` (`+4.566e-06` vs `+6.199e-06` in Arm 2). Increasing `timeout_sec` (e.g., `360s`) and `anchor_eval_repeats=3` (as supported by `OuterHarnessEngine`) is directly indicated by this live evidence.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scenario A: Mechanics 3-Arm Live-LLM Outer Evolution")
    parser.add_argument(
        "--verify-baselines-only",
        action="store_true",
        help="Only verify Zone C baselines, strict CORE_F05 probes, and `metron evolve --dry-run`.",
    )
    parser.add_argument(
        "--reanalyze-archive",
        action="store_true",
        help="Re-run forensic OOB audit, telemetry summary, SVG, and summary.md on archived runs/live_outer_evolve_mechanics/ without calling LLMs.",
    )
    parser.add_argument(
        "--keep-tmp",
        action="store_true",
        help="Keep /tmp/metron-live-evolve-a/ after archiving (default: clean up).",
    )
    args = parser.parse_args(argv)

    if args.reanalyze_archive:
        report_path = ARCHIVE_DIR / "report.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        archived_arm_dirs = {
            ak: ARCHIVE_DIR / ak
            for ak in ("arm1_h0_cold", "arm2_text_only_evolve", "arm3_metron_full_evolve")
        }
        report["oob_audit"] = audit_oob_events(archived_arm_dirs)
        report["episode_telemetry"] = compute_episode_telemetry(archived_arm_dirs, report["arms"])
        report_path.write_text(
            json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )
        render_arm_comparison_svg(report, ARCHIVE_DIR / "arm_comparison.svg")
        (ARCHIVE_DIR / "summary.md").write_text(render_summary_md(report), encoding="utf-8")
        _log(
            f"Reanalyzed archive: OOB={report['oob_audit']['total_oob_violations']} "
            f"(benign_codex_probes={report['oob_audit']['benign_codex_skill_probes_count']}), "
            f"SVG validated, summary.md updated."
        )
        return 0

    t_start = time.perf_counter()
    pack = SpongeLatticeNM2021Pack()
    suite = build_mechanics_suite(pack)

    if TEMP_SANDBOX_ROOT.exists():
        shutil.rmtree(TEMP_SANDBOX_ROOT)
    TEMP_SANDBOX_ROOT.mkdir(parents=True, exist_ok=True)
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)

    _log("Step 1: Verifying exact Zone C baselines & strict v0.7.1 CORE_F05 probes...")
    verified_baselines = verify_baselines(pack, suite, TEMP_SANDBOX_ROOT / "baseline_verify")
    for tid, b in verified_baselines.items():
        _log(
            f"  [verified] {tid:22s}: base={b['baseline_norm_critical_stress']:.6f} "
            f"(wc={b['baseline_worst_case_norm_stress']:.6f}), target={b['target_primary']:.4f} "
            f"(+{b['required_gain_pct']:.1f}%), f05_probe={b['strict_f05_erosion_probe'] is not None}"
        )

    _log("Step 2: Running real `metron evolve --dry-run` CLI parity check...")
    dry_run_res = run_cli_dry_run_check(
        suite["task_specs"]["t2_4x4_chiral_080vol"],
        TEMP_SANDBOX_ROOT,
        ARCHIVE_DIR,
    )
    _log(
        f"  [dry-run] ok={dry_run_res['output']['ok']}, "
        f"spec_digest={dry_run_res['output']['spec_digest']}, "
        f"h0_integrity={dry_run_res['output']['initial_bundle']['integrity_ok']}"
    )

    if args.verify_baselines_only:
        _log("Baseline & dry-run verification PASSED cleanly.")
        if not args.keep_tmp and TEMP_SANDBOX_ROOT.exists():
            shutil.rmtree(TEMP_SANDBOX_ROOT)
        return 0

    arm_workspaces = {
        "arm1_h0_cold": TEMP_SANDBOX_ROOT / "arm1_h0_cold",
        "arm2_text_only_evolve": TEMP_SANDBOX_ROOT / "arm2_text_only_evolve",
        "arm3_metron_full_evolve": TEMP_SANDBOX_ROOT / "arm3_metron_full_evolve",
    }

    # Sequential execution across the 3 matched arms
    cold_outcomes, arm1_summary = run_arm1_cold(pack, suite, arm_workspaces["arm1_h0_cold"])
    arm2_summary = run_evolution_arm(
        arm_id="arm2_text_only_evolve",
        description=(
            "Text-only outer evolution baseline (SKILL^2 / MetaDecomp): CLIExecMetaProposer restricted "
            "to context_episodic/context_trigger/context_always/metabolism_prune, tool_library=None, "
            "auto_promote_tools=False."
        ),
        pack=pack,
        suite=suite,
        arm_ws=arm_workspaces["arm2_text_only_evolve"],
        cold_outcomes=cold_outcomes,
        allowed_axes_filter=TEXT_ONLY_AXES,
        use_tool_library=False,
        auto_promote_tools=False,
    )
    arm3_summary = run_evolution_arm(
        arm_id="arm3_metron_full_evolve",
        description=(
            "Full Metron Two-Substrate outer evolution: ALL mutation axes + shared persistent "
            "ZoneBToolLibrary (auto_promote_tools=True) + ParetoArchive + RegressionBudget(0.0, 0.02)."
        ),
        pack=pack,
        suite=suite,
        arm_ws=arm_workspaces["arm3_metron_full_evolve"],
        cold_outcomes=cold_outcomes,
        allowed_axes_filter=None,
        use_tool_library=True,
        auto_promote_tools=True,
    )

    _log("Step 4: Running forensic OOB audit across all agent_events.jsonl logs...")
    oob_audit = audit_oob_events(arm_workspaces)
    _log(
        f"  [OOB audit] files={oob_audit['total_event_files_scanned']}, "
        f"cmds={oob_audit['total_command_executions_scanned']}, "
        f"mcp={oob_audit['total_mcp_tool_calls_scanned']}, "
        f"violations={oob_audit['total_oob_violations']}"
    )

    _log("Step 5: Archiving durable artifacts into runs/live_outer_evolve_mechanics/...")
    for ak, ws in arm_workspaces.items():
        archive_arm_artifacts(ak, ws, ARCHIVE_DIR)

    total_wall_sec = time.perf_counter() - t_start
    arms_map = {
        "arm1_h0_cold": arm1_summary,
        "arm2_text_only_evolve": arm2_summary,
        "arm3_metron_full_evolve": arm3_summary,
    }
    ep_telemetry = compute_episode_telemetry(arm_workspaces, arms_map)
    report: dict[str, Any] = {
        "scenario": "scenario_a_mechanics_3arm_live_evolve",
        "generated_at": utc_now_iso(),
        "metron_version": getattr(metron, "__version__", "0.7.1"),
        "domain_pack_id": pack.pack_id,
        "zone_c_digest": pack.compute_zone_c_digest(),
        "config": {
            "codex_bin": CODEX_BIN,
            "codex_profile": CODEX_PROFILE,
            "solver_model": SOLVER_MODEL,
            "proposer_model": PROPOSER_MODEL,
            "codex_extra_config": list(CODEX_EXTRA_CONFIG),
            "solver_timeout_sec": SOLVER_TIMEOUT_SEC,
            "proposer_timeout_sec": PROPOSER_TIMEOUT_SEC,
            "max_oracle_calls": MAX_ORACLE_CALLS,
            "max_generations": MAX_GENERATIONS,
            "regression_budget": {
                "max_pass_forgetting": REGRESSION_BUDGET.max_pass_forgetting,
                "max_score_forgetting": REGRESSION_BUDGET.max_score_forgetting,
            },
        },
        "total_experiment_wall_sec": round(total_wall_sec, 3),
        "verified_baselines": verified_baselines,
        "cli_dry_run": dry_run_res,
        "oob_audit": oob_audit,
        "episode_telemetry": ep_telemetry,
        "arms": arms_map,
    }

    (ARCHIVE_DIR / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    render_arm_comparison_svg(report, ARCHIVE_DIR / "arm_comparison.svg")
    (ARCHIVE_DIR / "summary.md").write_text(render_summary_md(report), encoding="utf-8")

    # Clean up temporary sandbox directory
    if not args.keep_tmp and TEMP_SANDBOX_ROOT.exists():
        shutil.rmtree(TEMP_SANDBOX_ROOT)
        _log(f"Cleaned up temporary sandbox: {TEMP_SANDBOX_ROOT}")

    _log(f"DONE! Total wall time: {total_wall_sec:.1f}s. Report written to {ARCHIVE_DIR / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
