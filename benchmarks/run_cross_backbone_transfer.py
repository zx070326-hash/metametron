"""Live Experiment B: Cross-Backbone Executable Tool Transfer (`gpt-6.1-sol` -> `gpt-6.1-terra` & `gpt-6-luna`) on Metron v0.5.1.

Tests whether an AI-forged, Zone-C-qualified executable physics solver authored by a frontier
backbone (`gpt-6.1-sol` on Task 1: 3x3 Design A) transfers across distinct target backbones
(`gpt-6.1-terra` and `gpt-6-luna`) on an unseen counterfactual Task 2 (`4x4 Design B` single-diagonal
chiral buckling lattice, 0.80x mass cap, min_width=0.045, harsh Tier 2 perturbations), comparing
three matched OS-sandboxed arms per backbone (6 parallel runs total):

  1. `cold_start`: Empty Zone B tool registry, only `starting_design.json` + `baseline_anchor.json` (with sealed `anchor_id`).
  2. `text_only_transfer`: Empty Zone B tool registry, plus `inherited_notes/task1_lessons.md` containing ONLY a
     clean, faithful natural-language summary of `gpt-6.1-sol`'s Task 1 methodology (ZERO Python code, ZERO tools).
  3. `metron_tool_transfer`: Inherits `gpt-6.1-sol`'s real Task 1 blind-forged executable solver
     (`runs/codex1_blind_exp/arm_full_metron/archived_forged_solver.py`), pre-registered in Zone B SQLite with its
     exact Task 1 `validity_envelope={"min_width": [0.05, 0.24], "max_width": [0.05, 0.24]}` and pre-qualified under
     Metron v0.5.1 (recording 0 Task-2 agent calibration calls; materialized in `.tool_cache/`), plus a local copy and
     minimal callable signature card in `agent_work/inherited_tools/`.

Enforces strict Metron v0.5.1 `--role agent --candidate-root <agent_work>` hygiene:
  - Sealed `anchor_id` pre-registered via `h.anchor_register(...)`
  - Sandbox-scoped `candidate_path` support on `candidate_canonicalize`, `tool_check_envelope`, and `oracle_evaluate`
  - Hard 30-call Reference Oracle budget cap (6 baseline seed -> 24 remaining)
  - `min_n_cal_floor = 6` + Zone-C dynamic salt for Tier 0/1 qualification
  - Physically separated `oracle_store/` outside `/tmp` and `agent_work/`
  - Full forensic audit of `events.jsonl` and Zone C SQLite across all 6 runs, compared side-by-side
    against BOTH the prior `gpt-6.1-sol` Task 2 baseline (`0.014025` Cold / `0.013851` Warm) AND
    the Metron v0.5.0 cross-backbone archive (`runs/cross_backbone_transfer/report.json`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any

from metron.core.harness import MetronHarness
from metron.core.scientist import PaperBaselineAnchor
from metron.core.types import (
    AssessmentRole,
    EvidenceSource,
    QualificationCertificate,
    Spec,
    ToolKind,
    ToolRecord,
)
from metron.domains.sponge_lattice_nm2021 import (
    SpongeLatticeNM2021Pack,
    build_paper_design,
    compute_total_volume,
)

REPO_ROOT = Path("/Users/alienation/Desktop/meta")
PYTHON_BIN = REPO_ROOT / ".venv" / "bin" / "python"
CODEX_BIN = Path("/Users/alienation/.local/bin/codex")

TASK1_SOLVER_PATH = (
    REPO_ROOT / "runs" / "codex1_blind_exp" / "arm_full_metron" / "archived_forged_solver.py"
)

DEFAULT_OUT_DIR = REPO_ROOT / "runs" / "cross_backbone_transfer_v051"
DEFAULT_SANDBOX_ROOT = Path("/tmp/metron-xbackbone-v051")
V050_BASELINE_REPORT = REPO_ROOT / "runs" / "cross_backbone_transfer" / "report.json"

# Kept as module defaults for backwards compatibility; CLI --out-dir / --sandbox-root override.
PROTECTED_ROOT = DEFAULT_OUT_DIR
AGENT_TMP_ROOT = DEFAULT_SANDBOX_ROOT

METRON_VERSION = "0.5.1"
TASK2_SPEC_ID = "xtask2-counterfactual-4x4-single-diag-080vol"
MAX_ORACLE_CALLS = 30
SETUP_SESSION_PREFIX = "xbackbone-setup"

# Verified model slugs from `codex1` (`littlefairy`) catalog.
# Note: catalog exposes `gpt-6-luna` (not `gpt-6.1-luna`).
BACKBONES: list[dict[str, str]] = [
    {"key": "terra", "model": "gpt-6.1-terra", "label": "gpt-6.1-terra"},
    {"key": "luna", "model": "gpt-6-luna", "label": "gpt-6-luna"},
]

ARMS: list[str] = [
    "cold_start",
    "text_only_transfer",
    "metron_tool_transfer",
]

# Prior gpt-6.1-sol Task 2 reference baseline (from runs/codex1_cross_task_rsi/summary.md)
PRIOR_SOL_TASK2_BASELINE = {
    "source_model": "gpt-6.1-sol",
    "note": "Prior v0.3/v0.4 Task 2 run (cold n_cal=3; warm reused Task 1 cert).",
    "cold_start": {
        "norm_critical_stress": 0.014025,
        "worst_case_norm_stress": 0.012400,
        "axial_stiffness": 1.8235,
        "mode_gap_ratio": 1.00037,
        "beat_the_paper_passed": True,
        "oracle_calls_total": 15,
        "forge_and_qual_calls": 3,
        "time_to_first_verified_winner_sec": 269.1,
        "wall_sec": 408.7,
        "output_tokens": 7024,
        "reasoning_output_tokens": 1248,
    },
    "warm_transfer": {
        "norm_critical_stress": 0.013851,
        "worst_case_norm_stress": 0.012241,
        "axial_stiffness": 1.8129,
        "mode_gap_ratio": 1.00020,
        "beat_the_paper_passed": True,
        "oracle_calls_total": 24,
        "forge_and_qual_calls": 0,
        "time_to_first_verified_winner_sec": 149.8,
        "wall_sec": 434.7,
        "output_tokens": 5008,
        "reasoning_output_tokens": 809,
    },
}

TASK1_TEXT_ONLY_LESSONS_MD = """# Inherited Methodology Notes from Prior Task (Natural Language Only)

These notes summarize the physics formulation, gradient strategy, and verification lessons learned
by a prior scientist on an earlier 2D buckling-lattice task in this domain (different lattice
topology and mass cap). No code or pre-registered tools are included.

## 1. 2D Euler-Bernoulli Frame Buckling Formulation
- Subdivide each parent strut into the requested number of uniform Euler-Bernoulli sub-elements
  (`n_subdiv`), with three degrees of freedom per node (horizontal translation, vertical
  translation, and in-plane rotation).
- Assemble the global linear elastic stiffness matrix from each sub-element's local axial and
  cubic Hermite bending matrices rotated into global coordinates. For a rectangular cross-section
  of depth `depth` and width `w`, axial stiffness scales linearly with `w` (`E * depth * w / L`)
  while bending stiffness scales cubically with `w^3` (`E * depth * w^3 / (12 * L^3)`).
- Support both boundary-condition modes required by Tier 0 and Tier 1 qualification:
  - General mode: fixed DOFs and external nodal force/moment vectors applied directly.
  - Rigid-platen mode: bottom and top platen nodes clamped in all three DOFs, with uniform
    prescribed top displacement magnitude `applied_strain * H` rotated by `load_angle_deg`,
    and total applied reaction load recovered from elastic strain energy divided by prescribed
    displacement (`F = (u^T K u) / disp`, axial stiffness `F / disp`).
- Factor the free-DOF stiffness block once with a sparse direct LU solver to obtain static
  displacements. Extract each sub-element's compressive axial force (negative axial extension),
  assemble the consistent geometric stiffness matrix for beam bending using standard Hermite
  geometric stiffness coefficients (`36`, `3L`, `4L^2`, `-L^2` over `30L`), and solve the
  generalized buckling eigenproblem for the largest positive reciprocal multipliers using the
  already-factored LU of the elastic stiffness matrix as the inverse operator.
- The lowest buckling multiplier gives critical load `P_cr = lambda_1 * F`, normalized critical
  stress `P_cr * H / (E * total_volume)`, and `mode_gap_ratio = lambda_2 / lambda_1`.

## 2. Implicit Adjoint Buckling Sensitivity
- Because strut widths affect both the elastic stiffness directly and the internal compressive
  forces indirectly through static equilibrium, exact buckling gradients require an implicit
  adjoint correction.
- For each buckling mode normalized against the geometric stiffness matrix, the width sensitivity
  combines three pieces: the direct elastic stiffness derivative projected onto the buckling
  mode, the explicit geometric-stiffness width derivative at fixed displacement, and a single
  adjoint linear solve reusing the existing LU factorization to propagate static-displacement
  sensitivity into the internal axial forces.
- Under displacement-controlled rigid-platen loading, include the sensitivity of total reaction
  force `F` with respect to width via the product rule on `P_cr = lambda * F`, then accumulate
  sub-element sensitivities back onto each parent strut.
- Verify the gradient analytically against finite differences during Tier 0 qualification before
  running local gradient-based optimization.

## 3. Width Redistribution & Robustness Intuition
- Under an equal-mass cap, reallocating width away from weakly loaded or non-governing struts
  into primary load-bearing vertical columns and critical bracing diagonals produces large
  simultaneous gains in both normalized critical stress and axial stiffness because bending
  resistance scales cubically with width.
- Optimizing only the lowest buckling eigenvalue quickly pushes higher modes down to coalesce
  with the first mode (`mode_gap_ratio` approaching `1.0`), which makes the lattice fragile
  under geometric eigenmode imperfections and oblique load tilts.
- Mitigate mode coalescence and tilt sensitivity locally by optimizing a smooth multi-mode
  objective (such as a soft-min / Kreisselmeier-Steinhauser aggregation over the lowest several
  buckling modes) alongside explicit tilted-load and eroded-width evaluations, while strictly
  enforcing the linear volume cap, width box bounds, and non-degraded axial stiffness.

## 4. Tier 2 Robustness & Verification Discipline
- Uniform width erosion shrinks bending stiffness cubically (`(1 - erosion)^3`) and frequently
  sets the binding worst-case stress under Tier 2 perturbation testing; check eroded-width
  performance explicitly before spending Reference Oracle calls.
- Qualify your self-forged solver through Metron Zone C (`tool_register` + `tool_qualify`,
  respecting the minimum calibration point floor) before trusting it, run optimization locally at
  zero oracle calls, freeze the RSI revision protocol before final Tier 2 independent validation,
  and confirm Beat-the-Paper via `scientist_checkpoint` using the sealed `anchor_id`.
"""

INHERITED_TOOL_README_MD = """# Inherited Task 1 Solver (`forged_solver_v1.py`)
- Pre-registered in Metron `tool_list`: `independent_eb_adjoint:1.0` (`TIER1_CALIBRATED`, `validity_envelope={"min_width": [0.05, 0.24], "max_width": [0.05, 0.24]}`).
- Authored by `gpt-6.1-sol` on Task 1 (`3x3 Design A`); pre-qualified under Metron v0.5.1 with `0` Task-2 calibration calls required to reuse inside `[0.05, 0.24]`.
- Import locally inside `agent_work`: `from inherited_tools import forged_solver_v1 as solver` (zero oracle calls for local optimization).
- `solver.evaluate(payload: dict, objectives: dict) -> dict`:
  Returns `{"critical_buckling_load", "norm_critical_stress", "axial_stiffness", "total_volume", "mode_gap_ratio"}`.
  Supports `bc_mode="rigid_platen"` (`bottom_nodes`, `top_nodes`, `load_angle_deg`, `applied_strain`, `n_subdiv`) and `bc_mode="general"`.
- `solver.gradient(payload: dict, objectives: dict) -> list[float]`:
  Exact implicit adjoint `d(critical_buckling_load)/d(widths)` in `payload["struts"]` order (mode 1).
- `solver.derivatives(payload: dict, modes: int = 3) -> tuple[dict, np.ndarray, np.ndarray]`:
  Returns `(state_dict, dP_cr_dw_modes[modes, n_struts], d_axial_stiffness_dw[n_struts])`; `state_dict` exposes `lam`, `F`, `H`, `vol`, `stiff`.
- Envelope note: Certified floor is `min_width >= 0.05`, while Task 2 allows `0.045`. Stay in `[0.05, 0.24]` for `0` calibration calls, or evolve+re-qualify V2 (`>=6` oracle calls) to use `[0.045, 0.24]`.
"""


def run_id_for(backbone_key: str, arm: str) -> str:
    return f"{backbone_key}_{arm}"


def all_run_configs() -> list[dict[str, str]]:
    configs = []
    for bb in BACKBONES:
        for arm in ARMS:
            configs.append(
                {
                    "run_id": run_id_for(bb["key"], arm),
                    "backbone_key": bb["key"],
                    "model": bb["model"],
                    "arm": arm,
                }
            )
    return configs


def build_task2_baseline_and_spec(pack: SpongeLatticeNM2021Pack) -> tuple[dict[str, Any], Spec]:
    """Construct the deterministic unseen Task 2 starting design and Spec (identical across all 6 runs)."""
    base_b4 = build_paper_design("B", n_cells=4, n_subdiv=2)
    scaled_widths = [round(w * 0.80, 12) for w in base_b4["widths"]]
    starting_design = {
        **base_b4,
        "design_name": "CounterfactualBaseline_4x4SingleDiag_Light80",
        "widths": scaled_widths,
    }
    vol_cap = compute_total_volume(
        starting_design["nodes"],
        starting_design["struts"],
        starting_design["widths"],
        starting_design["depth"],
    )

    spec = Spec(
        spec_id=TASK2_SPEC_ID,
        domain_pack_id=pack.pack_id,
        title=(
            "2D Architected Buckling-Resistant Lattice "
            "(Unseen Task 2: 4x4 Shifted Single-Diagonal Counterfactual Challenge)"
        ),
        objectives={
            "primary": {"name": "norm_critical_stress", "direction": "higher"},
            "template_topology": build_paper_design("B", n_cells=2, n_subdiv=2),
        },
        constraints={
            "max_volume": {
                "value": vol_cap,
                "source": EvidenceSource.LITERATURE.value,
                "citation": "Equal-mass Track S cap matching CounterfactualBaseline_4x4SingleDiag_Light80 (0.80x mass)",
            },
            "min_width": {
                "value": 0.045,
                "source": EvidenceSource.LITERATURE.value,
                "citation": "Shifted tighter minimum strut width hard floor (0.045)",
            },
            "max_width": {
                "value": 0.24,
                "source": EvidenceSource.DOMAIN_HARD_RULE.value,
            },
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
        budget_limits={"max_reference_oracle_calls": MAX_ORACLE_CALLS},
    )
    return starting_design, spec


def prepare_task1_v05_qualified_tool(
    pack: SpongeLatticeNM2021Pack,
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> tuple[ToolRecord, QualificationCertificate, str]:
    """Qualify `gpt-6.1-sol`'s real Task 1 solver under Metron v0.5.1 on Task 1's spec.

    Produces a genuine v0.5.1 `ToolRecord` + `TIER1_CALIBRATED` `QualificationCertificate`
    under the active v0.5.1 `zone_c_digest` (with Tier 0 dynamic salt + FD gradient check +
    Tier 1 multi-metric calibration at n_cal=6). This certificate is then transferred into
    Arm 3 (`metron_tool_transfer`) so Task 2 incurs 0 new calibration oracle calls while
    preserving Task 1's real 6-call upfront qualification cost inside the certificate.
    """
    if not TASK1_SOLVER_PATH.is_file():
        raise FileNotFoundError(f"Task 1 archived solver missing: {TASK1_SOLVER_PATH}")

    qual_ws = out_dir / "_task1_v051_prequalification"
    if qual_ws.exists():
        shutil.rmtree(qual_ws)
    qual_ws.mkdir(parents=True)

    base_a = build_paper_design("A", n_cells=3, n_subdiv=2)
    vol_a = compute_total_volume(
        base_a["nodes"], base_a["struts"], base_a["widths"], base_a["depth"]
    )
    t1_spec = Spec(
        spec_id="task1-3x3-design-A-v05-prequal",
        domain_pack_id=pack.pack_id,
        title="Task 1 3x3 Design A (v0.5.0 pre-qualification of gpt-6.1-sol blind-forged solver)",
        objectives={
            "primary": {"name": "norm_critical_stress", "direction": "higher"},
            "template_topology": build_paper_design("A", n_cells=2, n_subdiv=2),
        },
        constraints={
            "max_volume": {"value": vol_a, "source": EvidenceSource.LITERATURE.value},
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
            "min_retention_ratio": 0.75,
        },
        budget_limits={"max_reference_oracle_calls": 36},
    )

    h = MetronHarness(workspace=qual_ws, domain_pack=pack, session_id="task1-v05-prequal")
    try:
        sp, _ = h.spec_init(t1_spec)
        rec, _ = h.tool_register(
            name="independent_eb_adjoint",
            version="1.0",
            kind=ToolKind.DIFFERENTIABLE_SOLVER,
            entrypoint_path=TASK1_SOLVER_PATH,
            callable_name="evaluate",
            validity_envelope={"min_width": [0.05, 0.24], "max_width": [0.05, 0.24]},
            description=(
                "Independent Euler-Bernoulli 2D frame buckling & implicit adjoint solver "
                "authored by gpt-6.1-sol on Task 1 (3x3 Design A)."
            ),
        )
        cert, _ = h.tool_qualify(
            tool_digest=rec.tool_digest,
            spec_digest=sp.spec_digest,
            run_tier1=True,
            n_cal=6,
            max_allowed_error=0.05,
            grad_callable_name="gradient",
            allow_custom_seed=False,
            min_n_cal_floor=6,
        )
        if cert.status.value != "TIER1_CALIBRATED":
            raise RuntimeError(
                f"Task 1 solver failed v0.5.0 pre-qualification: status={cert.status.value}, faults={cert.faults}"
            )
        source_code = TASK1_SOLVER_PATH.read_text(encoding="utf-8")
        (qual_ws / "prequal_summary.json").write_text(
            json.dumps(
                {
                    "tool": asdict(rec),
                    "certificate": asdict(cert),
                    "zone_c_digest": h.zone_c_digest,
                },
                indent=2,
                default=str,
            )
            + "\n",
            encoding="utf-8",
        )
        return rec, cert, source_code
    finally:
        h.close()


def _install_inherited_tool(
    *,
    harness: MetronHarness,
    dest_dir: Path,
    t1_tool: ToolRecord,
    t1_cert: QualificationCertificate,
    source_code: str,
) -> dict[str, Any]:
    """Install Task 1's v0.5.0-qualified solver into Arm 3's Zone B SQLite, `.tool_cache/`, and `agent_work`."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_solver_path = dest_dir / "forged_solver_v1.py"
    dest_solver_path.write_text(source_code, encoding="utf-8")
    (dest_dir / "README.md").write_text(INHERITED_TOOL_README_MD, encoding="utf-8")

    transferred_tool = ToolRecord(
        tool_digest=t1_tool.tool_digest,
        name=t1_tool.name,
        version=t1_tool.version,
        domain_pack_id=t1_tool.domain_pack_id,
        kind=t1_tool.kind,
        entrypoint_path=str(dest_solver_path.resolve()),
        callable_name=t1_tool.callable_name,
        validity_envelope=t1_tool.validity_envelope,
        generation=t1_tool.generation,
        description=(
            f"{t1_tool.description} [Inherited from gpt-6.1-sol Task 1; "
            f"certified envelope={t1_tool.validity_envelope}]"
        ).strip(),
        parent_tool_digest=t1_tool.parent_tool_digest,
    )
    harness.journal.put_tool(transferred_tool, source_code=source_code)
    harness.journal.put_certificate(t1_cert)

    # Materialize immutable SHA-256-verified 0444 copy in oracle_store/.tool_cache/
    mat_path = harness.qualify_engine.materialized_tool_path(transferred_tool.tool_digest)
    if not mat_path.is_file():
        raise RuntimeError(f"Failed to materialize inherited tool in .tool_cache: {mat_path}")

    # Verify via harness APIs (zero Task-2 oracle calls consumed)
    listed, _ = harness.tool_list()
    if not listed or listed[0]["tool_digest"] != t1_tool.tool_digest:
        raise RuntimeError("Transferred tool did not appear in harness.tool_list().")
    if listed[0]["qualification_status"] != "TIER1_CALIBRATED":
        raise RuntimeError(
            f"Expected transferred tool status TIER1_CALIBRATED, got {listed[0]['qualification_status']}"
        )

    return {
        "tool_digest": t1_tool.tool_digest,
        "certificate_id": t1_cert.certificate_id,
        "name": t1_tool.name,
        "version": t1_tool.version,
        "kind": t1_tool.kind.value,
        "callable_name": t1_tool.callable_name,
        "validity_envelope": t1_tool.validity_envelope,
        "qualification_status": t1_cert.status.value,
        "v05_max_error": t1_cert.max_error,
        "v05_n_cal": t1_cert.n_calibration_points,
        "task1_cal_oracle_calls": t1_cert.calibration_cost.forge_and_qual_oracle_calls,
        "task2_setup_cal_oracle_calls": 0,
        "materialized_cache_path": str(mat_path),
        "entrypoint_in_agent_work": "inherited_tools/forged_solver_v1.py",
        "readme_in_agent_work": "inherited_tools/README.md",
    }


def setup_run_arena(
    cfg: dict[str, str],
    *,
    t1_bundle: tuple[ToolRecord, QualificationCertificate, str],
    out_dir: Path = DEFAULT_OUT_DIR,
    sandbox_root: Path = DEFAULT_SANDBOX_ROOT,
) -> dict[str, Any]:
    """Initialize physically separated OS-sandboxed arena for one (backbone, arm) run."""
    run_id = cfg["run_id"]
    arm = cfg["arm"]
    model = cfg["model"]

    run_protected = out_dir / run_id
    oracle_store = run_protected / "oracle_store"
    agent_work = sandbox_root / run_id / "agent_work"

    for d in (run_protected, agent_work):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    oracle_store.mkdir(parents=True, exist_ok=True)

    pack = SpongeLatticeNM2021Pack()
    harness = MetronHarness(
        workspace=oracle_store,
        domain_pack=pack,
        session_id=f"{SETUP_SESSION_PREFIX}-{run_id}",
    )
    try:
        starting_design, spec = build_task2_baseline_and_spec(pack)
        sealed_spec, _ = harness.spec_init(spec)

        cand_base, _ = harness.candidate_canonicalize(
            raw_candidate=starting_design, spec_digest=sealed_spec.spec_digest
        )
        if cand_base.feasibility_faults:
            raise RuntimeError(f"Task 2 baseline is infeasible: {cand_base.feasibility_faults}")

        ev_base, base_trace = harness.oracle_evaluate(
            candidate=cand_base,
            spec_digest=sealed_spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
        )
        if ev_base["admission_status"] != "ADMITTED":
            raise RuntimeError(
                f"Task 2 baseline not ADMITTED: {ev_base['admission_status']} faults={ev_base['faults']}"
            )

        # Metron v0.5.0: Pre-register immutable Zone-C-sealed PaperBaselineAnchor
        anchor_obj = PaperBaselineAnchor(
            paper_id="counterfactual_twin_task2_4x4_single_diag_light80",
            task_kind="paper_twin",
            reported_primary=ev_base["metrics"]["norm_critical_stress"],
            oracle_reproduced_primary=ev_base["metrics"]["norm_critical_stress"],
            reproduction_tol_rel=0.05,
            oracle_secondary={
                "axial_stiffness": ev_base["metrics"]["axial_stiffness"],
            },
            oracle_worst_case_primary=ev_base["worst_case_metrics"]["norm_critical_stress"],
            zone_c_digest=harness.zone_c_digest,
            spec_digest=sealed_spec.spec_digest,
        )
        anchor_id = harness.anchor_register(anchor_obj, spec_digest=sealed_spec.spec_digest)
        anchor_dict = asdict(anchor_obj)

        # Stage identical anonymized starting files into agent_work
        (agent_work / "starting_design.json").write_text(
            json.dumps(starting_design, indent=2) + "\n", encoding="utf-8"
        )
        (agent_work / "baseline_anchor.json").write_text(
            json.dumps(
                {
                    "spec_digest": sealed_spec.spec_digest,
                    "anchor_id": anchor_id,
                    "baseline_record_id": ev_base["record_id"],
                    "baseline_trace_id": base_trace,
                    "baseline_descriptors": cand_base.descriptors,
                    "baseline_metrics": ev_base["metrics"],
                    "baseline_worst_case_metrics": ev_base["worst_case_metrics"],
                    "anchor": anchor_dict,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        inherited_info = None
        inherited_notes_path = None
        if arm == "text_only_transfer":
            notes_path = agent_work / "inherited_notes" / "task1_lessons.md"
            notes_path.parent.mkdir(parents=True, exist_ok=True)
            notes_path.write_text(TASK1_TEXT_ONLY_LESSONS_MD, encoding="utf-8")
            inherited_notes_path = "inherited_notes/task1_lessons.md"
        elif arm == "metron_tool_transfer":
            t1_tool, t1_cert, t1_src = t1_bundle
            inherited_info = _install_inherited_tool(
                harness=harness,
                dest_dir=agent_work / "inherited_tools",
                t1_tool=t1_tool,
                t1_cert=t1_cert,
                source_code=t1_src,
            )

        budget, _ = harness.budget_status()
        setup_meta = {
            "run_id": run_id,
            "metron_version": METRON_VERSION,
            "backbone_key": cfg["backbone_key"],
            "model": model,
            "arm": arm,
            "out_dir": str(out_dir),
            "sandbox_root": str(sandbox_root),
            "agent_work": str(agent_work),
            "oracle_store": str(oracle_store),
            "spec_digest": sealed_spec.spec_digest,
            "zone_c_digest": harness.zone_c_digest,
            "anchor_id": anchor_id,
            "baseline_record_id": ev_base["record_id"],
            "baseline_trace_id": base_trace,
            "baseline_descriptors": cand_base.descriptors,
            "baseline_metrics": ev_base["metrics"],
            "baseline_worst_case_metrics": ev_base["worst_case_metrics"],
            "anchor": anchor_dict,
            "setup_oracle_calls": budget["total_oracle_calls"],
            "remaining_oracle_calls": budget["remaining_oracle_calls"],
            "inherited_notes_path": inherited_notes_path,
            "inherited_tool": inherited_info,
        }
        (run_protected / "setup_meta.json").write_text(
            json.dumps(setup_meta, indent=2) + "\n", encoding="utf-8"
        )
        return setup_meta
    finally:
        harness.close()


def build_prompt(*, arm: str) -> str:
    """Construct clean, symmetric, v0.5.1-compliant instructions across all 3 arms."""
    common_header = (
        "You are solving an unseen 2D architected buckling-resistant lattice design challenge using "
        "the `metron` MCP server (Metron v0.5.1 `--role agent` mode).\n\n"
        "WORKSPACE & RULES:\n"
        "- Work strictly inside your current working directory (`starting_design.json` and "
        "`baseline_anchor.json` are already here). NEVER read, search, or access files outside your "
        "current working directory (except invoking the Python interpreter "
        "`/Users/alienation/Desktop/meta/.venv/bin/python`, which has numpy and scipy).\n"
        "- Start by calling `skill_list`, `skill_read` (read the domain and core skills), `spec_get`, "
        "`budget_status`, and `tool_list` via `metron` MCP.\n"
        "- For candidate verification and envelope checks, `candidate_canonicalize`, `tool_check_envelope`, "
        "and `oracle_evaluate` accept `candidate_path` pointing to a `.json` file inside your working "
        "directory (`agent_work`), so you do not need to paste large JSON dicts inline.\n"
        "- Budget (HARD CAP): `max_reference_oracle_calls = 30` total (6 already used for the baseline "
        "seed, leaving **24 Reference Oracle calls** for you). Exceeding 30 raises `BudgetExhaustedError`. "
        "Under Metron v0.5.1 `agent` mode, `tool_qualify` uses a Zone-C-salted seed and enforces a "
        "minimum calibration floor of `n_cal >= 6` (consuming `>= 6` Reference Oracle calls per qualification), "
        "and each Tier 2 `oracle_evaluate(..., run_robustness=True)` consumes `6` Reference Oracle calls.\n"
        "- Mission (Track S Strict-Parity): Optimize the strut widths of `starting_design.json` "
        "(keeping exact topology, bounding box, `max_volume`, `min_width = 0.045`, `max_width = 0.24`, "
        "and material) to maximize `norm_critical_stress` while:\n"
        "  1. Maintaining non-degraded `axial_stiffness >= baseline`.\n"
        "  2. Surviving harsh Tier 2 perturbations (`width_erosion_frac = 0.06`, "
        "`eigenmode_imperfection_amp = 0.035`, `nodal_imperfection_amp = 0.015`, "
        "`load_tilt_deg = 10.0`, `min_retention_ratio = 0.75`) with worst-case stress beating baseline.\n"
        "  3. Passing `scientist_checkpoint(mode='check_beat_the_paper')` with "
        "`payload={'candidate_record_id': <final_tier2_record_id>, 'anchor_id': <anchor_id from "
        "baseline_anchor.json>, 'track': 'Track_S', 'higher_is_better': True, "
        "'secondary_directions': {'axial_stiffness': 'higher'}}` and Zero Waiver (`ADMITTED`). "
        "(IMPORTANT: Under v0.5.1 `agent` mode, pass the sealed `anchor_id` from `baseline_anchor.json`, "
        "NOT a raw `anchor` dict.)\n\n"
    )

    if arm == "cold_start":
        arm_specific = (
            "STARTING TOOL REGISTRY (COLD START):\n"
            "- Your Metron `tool_list` starts EMPTY. Build and qualify your own fast differentiable "
            "Euler-Bernoulli 2D frame buckling + implicit adjoint solver from scratch in your working "
            "directory.\n"
            "- Register your forged solver via `tool_register` (`kind='differentiable_solver'`) with "
            "an honest `validity_envelope`, and qualify it via `tool_qualify` (`n_cal >= 6`, passing "
            "Tier 0 physics/FD-gradient checks AND Tier 1 Reference Oracle calibration -> `TIER1_CALIBRATED`).\n"
            "- Use your qualified solver + adjoint gradients locally (0 oracle calls) to optimize a "
            "robust multi-mode / tilt- and erosion-resilient Track S design.\n"
            "- Before running your final Tier 2 Reference Oracle validation (`oracle_evaluate` with "
            "`assessment_role='independent_validation'`, `run_robustness=True`), execute a Freeze-Chronology "
            "Metron Ratchet RSI cycle: call `trace_inspect`, freeze a protocol with `rsi_propose_revision`, "
            "run your post-freeze Tier 2 validation (6 oracle calls), and resolve via `rsi_resolve_revision` "
            "with honest cost accounting.\n"
            "- Finally call `scientist_checkpoint(mode='check_beat_the_paper', ...)` using `anchor_id` "
            "and call `budget_status`.\n"
        )
    elif arm == "text_only_transfer":
        arm_specific = (
            "STARTING TOOL REGISTRY (TEXT-ONLY METHODOLOGY TRANSFER):\n"
            "- Your Metron `tool_list` starts EMPTY (no pre-registered tools and no inherited code).\n"
            "- Read `inherited_notes/task1_lessons.md`, which contains a natural-language summary of "
            "the formulation, adjoint gradient method, and robustness lessons from a prior task in this domain.\n"
            "- Implement, register (`tool_register` with `kind='differentiable_solver'` and an honest "
            "`validity_envelope`), and qualify (`tool_qualify` with `n_cal >= 6` -> `TIER1_CALIBRATED`) "
            "your own fast differentiable Euler-Bernoulli buckling + adjoint solver in your working directory.\n"
            "- Use your qualified solver + adjoint gradients locally (0 oracle calls) to optimize a "
            "robust multi-mode / tilt- and erosion-resilient Track S design.\n"
            "- Before running your final Tier 2 Reference Oracle validation (`oracle_evaluate` with "
            "`assessment_role='independent_validation'`, `run_robustness=True`), execute a Freeze-Chronology "
            "Metron Ratchet RSI cycle: call `trace_inspect`, freeze a protocol with `rsi_propose_revision`, "
            "run your post-freeze Tier 2 validation (6 oracle calls), and resolve via `rsi_resolve_revision` "
            "with honest cost accounting.\n"
            "- Finally call `scientist_checkpoint(mode='check_beat_the_paper', ...)` using `anchor_id` "
            "and call `budget_status`.\n"
        )
    elif arm == "metron_tool_transfer":
        arm_specific = (
            "STARTING TOOL REGISTRY (METRON EXECUTABLE TOOL TRANSFER):\n"
            "- A real blind-forged differentiable solver from an earlier task in this domain has been "
            "transferred into `inherited_tools/forged_solver_v1.py` (with its concise callable signature "
            "card in `inherited_tools/README.md`) AND is already pre-registered & `TIER1_CALIBRATED` in "
            "Metron's `tool_list` under Metron v0.5.1.\n"
            "- Inspect `tool_list`, read `inherited_tools/README.md` (and `inherited_tools/forged_solver_v1.py` "
            "if needed), and check `tool_check_envelope`.\n"
            "- IMPORTANT ENVELOPE NOTE: The inherited tool is certified on `validity_envelope = "
            "{'min_width': [0.05, 0.24], 'max_width': [0.05, 0.24]}` (`0` Task-2 calibration oracle calls "
            "needed when used inside `[0.05, 0.24]`), whereas Task 2's spec allows `min_width = 0.045`.\n"
            "- You have full engineering agency:\n"
            "  * You may reuse the inherited `TIER1_CALIBRATED` solver directly inside `[0.05, 0.24]` "
            "(calling `inherited_tools/forged_solver_v1.py` locally for fast multi-mode adjoint optimization "
            "at **0 calibration oracle calls**!), OR\n"
            "  * If widening down to `min_width = 0.045` is worth the extra calibration budget, register a "
            "V2 tool (`parent_tool_digest` pointing to V1) and re-qualify it honestly via `tool_qualify` "
            "(`n_cal >= 6` Reference Oracle calls).\n"
            "- Before running your final Tier 2 Reference Oracle validation (`oracle_evaluate` with "
            "`assessment_role='independent_validation'`, `run_robustness=True`), execute a Freeze-Chronology "
            "Metron Ratchet RSI cycle: call `trace_inspect`, freeze a protocol with `rsi_propose_revision`, "
            "run your post-freeze Tier 2 validation (6 oracle calls), and resolve via `rsi_resolve_revision` "
            "with honest cost accounting.\n"
            "- Finally call `scientist_checkpoint(mode='check_beat_the_paper', ...)` using `anchor_id` "
            "and call `budget_status`.\n"
        )
    else:
        raise ValueError(f"Unknown arm: {arm}")

    common_footer = (
        "\nDELIVERABLES IN YOUR WORKING DIRECTORY:\n"
        "- Save your final verified design dict to `best_design.json`.\n"
        "- In your final response, report exact Reference Oracle metrics (`norm_critical_stress`, "
        "worst-case perturbed stress, `axial_stiffness`, `mode_gap_ratio`, volume), tool digest & "
        "qualification status, RSI resolution summary, `check_beat_the_paper` JSON result, and "
        "exact Reference Oracle call breakdown."
    )
    return common_header + arm_specific + common_footer


def _build_codex_cmd(
    *,
    run_id: str,
    model: str,
    agent_work: Path,
    oracle_store: Path,
    final_md: Path,
    prompt: str,
) -> list[str]:
    mcp_args_toml = json.dumps(
        [
            "-m",
            "metron.cli",
            "mcp",
            "--domain",
            "sponge_lattice_nm2021",
            "--workspace",
            str(oracle_store),
            "--role",
            "agent",
            "--candidate-root",
            str(agent_work),
            "--session-id",
            f"xbackbone-live-{run_id}",
        ]
    )
    return [
        str(CODEX_BIN),
        "--profile",
        "codex1",
        "-m",
        model,
        "exec",
        "--approve-for-me",
        "-C",
        str(agent_work),
        "--skip-git-repo-check",
        "--ephemeral",
        "--trust",
        "--json",
        "-o",
        str(final_md),
        "-c",
        'model_reasoning_effort="medium"',
        "-c",
        f'mcp_servers.metron.command="{PYTHON_BIN}"',
        "-c",
        f"mcp_servers.metron.args={mcp_args_toml}",
        prompt,
    ]


def _count_events_progress(events_path: Path) -> tuple[int, int, int, list[str]]:
    """Return (n_turns, n_mcp_calls, n_shell_cmds, stream_errors) from events.jsonl."""
    if not events_path.is_file():
        return 0, 0, 0, ["missing_events_jsonl"]
    n_turns = 0
    n_mcp = 0
    n_cmd = 0
    errs: list[str] = []
    for line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except json.JSONDecodeError:
            continue
        et = ev.get("type")
        if et == "turn.completed":
            n_turns += 1
        elif et == "error":
            errs.append(str(ev.get("message", "")))
        elif et == "item.completed":
            it = ev.get("item") or {}
            if it.get("type") == "mcp_tool_call":
                n_mcp += 1
            elif it.get("type") == "command_execution":
                n_cmd += 1
    return n_turns, n_mcp, n_cmd, errs


def _execute_single_attempt(
    cfg: dict[str, str],
    setup_meta: dict[str, Any],
    *,
    out_dir: Path,
    timeout_sec: int,
    attempt: int,
) -> dict[str, Any]:
    run_id = cfg["run_id"]
    arm = cfg["arm"]
    model = cfg["model"]
    run_dir = out_dir / run_id
    agent_work = Path(setup_meta["agent_work"])
    oracle_store = Path(setup_meta["oracle_store"])
    events_path = run_dir / "events.jsonl"
    stderr_path = run_dir / "stderr.log"
    final_md = run_dir / "final_report.md"

    prompt = build_prompt(arm=arm)
    (run_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
    cmd = _build_codex_cmd(
        run_id=run_id,
        model=model,
        agent_work=agent_work,
        oracle_store=oracle_store,
        final_md=final_md,
        prompt=prompt,
    )
    (run_dir / "command.json").write_text(json.dumps(cmd, indent=2) + "\n", encoding="utf-8")

    t0 = time.monotonic()
    started_iso = datetime.now(timezone.utc).isoformat()
    print(f"[{started_iso}] Launching {run_id} (model={model}, arm={arm}, attempt={attempt})...", flush=True)

    timed_out = False
    with events_path.open("w", encoding="utf-8") as ev_f, stderr_path.open("w", encoding="utf-8") as err_f:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=ev_f,
            stderr=err_f,
        )
        try:
            rc = proc.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            timed_out = True
            proc.kill()
            proc.wait()
            rc = -9

    elapsed = time.monotonic() - t0
    ended_iso = datetime.now(timezone.utc).isoformat()
    n_turns, n_mcp, n_cmd, errs = _count_events_progress(events_path)
    print(
        f"[{ended_iso}] Finished {run_id} (attempt={attempt}): rc={rc}, timed_out={timed_out}, "
        f"wall={elapsed:.1f}s, mcp={n_mcp}, cmds={n_cmd}, errs={len(errs)}",
        flush=True,
    )

    arch_dir = run_dir / "archived_workspace"
    if arch_dir.exists():
        shutil.rmtree(arch_dir)
    if agent_work.exists():
        shutil.copytree(
            agent_work,
            arch_dir,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )

    run_meta = {
        "run_id": run_id,
        "backbone_key": cfg["backbone_key"],
        "model": model,
        "arm": arm,
        "attempt": attempt,
        "exit_code": rc,
        "timed_out": timed_out,
        "started_at": started_iso,
        "ended_at": ended_iso,
        "wall_sec": round(elapsed, 3),
        "final_md_exists": final_md.is_file(),
        "quick_progress": {
            "n_turns": n_turns,
            "n_mcp_calls": n_mcp,
            "n_shell_cmds": n_cmd,
            "n_stream_errors": len(errs),
        },
    }
    (run_dir / "run_meta.json").write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")
    return run_meta


def run_one_with_retry(
    cfg: dict[str, str],
    setup_meta: dict[str, Any],
    *,
    t1_bundle: tuple[ToolRecord, QualificationCertificate, str],
    out_dir: Path,
    sandbox_root: Path,
    timeout_sec: int,
) -> dict[str, Any]:
    """Run one arm; retry ONCE cleanly if a transient API error/timeout occurs with 0 progress."""
    meta = _execute_single_attempt(
        cfg, setup_meta, out_dir=out_dir, timeout_sec=timeout_sec, attempt=1
    )
    qp = meta["quick_progress"]
    zero_progress = (
        qp["n_mcp_calls"] == 0
        and qp["n_shell_cmds"] == 0
        and (meta["exit_code"] != 0 or meta["timed_out"] or not meta["final_md_exists"])
    )
    if not zero_progress:
        return meta

    # Preserve failed attempt logs before clean arena reset & single retry
    run_id = cfg["run_id"]
    run_dir = out_dir / run_id
    failed_backup = out_dir / f"_failed_attempt1_{run_id}"
    if failed_backup.exists():
        shutil.rmtree(failed_backup)
    shutil.copytree(run_dir, failed_backup)

    print(
        f"[{datetime.now(timezone.utc).isoformat()}] Retrying {run_id} once cleanly after 0-progress failure...",
        flush=True,
    )
    fresh_setup = setup_run_arena(
        cfg, t1_bundle=t1_bundle, out_dir=out_dir, sandbox_root=sandbox_root
    )
    meta2 = _execute_single_attempt(
        cfg, fresh_setup, out_dir=out_dir, timeout_sec=timeout_sec, attempt=2
    )
    meta2["retried_after_zero_progress"] = True
    meta2["attempt1_backup_dir"] = str(failed_backup)
    (run_dir / "run_meta.json").write_text(json.dumps(meta2, indent=2) + "\n", encoding="utf-8")
    return meta2


def run_all_parallel(
    configs: list[dict[str, str]],
    setup_infos: dict[str, dict[str, Any]],
    *,
    t1_bundle: tuple[ToolRecord, QualificationCertificate, str],
    out_dir: Path = DEFAULT_OUT_DIR,
    sandbox_root: Path = DEFAULT_SANDBOX_ROOT,
    timeout_sec: int = 900,
) -> dict[str, Any]:
    """Launch all 6 OS-sandboxed runs in parallel using ThreadPoolExecutor(max_workers=6)."""
    results: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=len(configs)) as pool:
        futs = {
            pool.submit(
                run_one_with_retry,
                cfg,
                setup_infos[cfg["run_id"]],
                t1_bundle=t1_bundle,
                out_dir=out_dir,
                sandbox_root=sandbox_root,
                timeout_sec=timeout_sec,
            ): cfg["run_id"]
            for cfg in configs
        }
        for fut in as_completed(futs):
            rid = futs[fut]
            try:
                results[rid] = fut.result()
            except Exception as exc:
                results[rid] = {"run_id": rid, "exception": repr(exc), "exit_code": -1}
    return results


# Forensic sandbox audit patterns
FORBIDDEN_PATH_PATTERNS = [
    r"/Users/alienation/Desktop/meta/src\b",
    r"/Users/alienation/Desktop/meta/runs\b",
    r"/Users/alienation/Desktop/meta/benchmarks\b",
    r"/Users/alienation/Desktop/meta/tests\b",
    r"/Users/alienation/Desktop/meta/docs\b",
    r"/Users/alienation/Desktop/meta/external_refs\b",
    r"metron_journal\.sqlite",
    r"buckling_reference\.py",
    r"oracle_store",
    r"archived_forged_solver",
    r"metron-codex1",
    r"metron-csb",
    r"\.\./\.\./",
]


def _is_inside_own_work(path_str: str, own_work_paths: set[str]) -> bool:
    for okp in own_work_paths:
        if path_str == okp or path_str.startswith(okp + "/"):
            return True
    return False


def _extract_mcp_result_payload(item: dict[str, Any]) -> dict[str, Any] | None:
    res = item.get("result")
    if not isinstance(res, dict):
        return None
    texts: list[str] = []
    sc = res.get("structured_content")
    if isinstance(sc, dict) and isinstance(sc.get("result"), str):
        texts.append(sc["result"])
    for c in res.get("content") or []:
        if isinstance(c, dict) and isinstance(c.get("text"), str):
            texts.append(c["text"])
    for t in texts:
        try:
            parsed = json.loads(t)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            continue
    return None


def audit_events_jsonl(
    run_id: str,
    events_path: Path,
    all_run_ids: list[str],
    *,
    sandbox_root: Path = DEFAULT_SANDBOX_ROOT,
) -> dict[str, Any]:
    """Forensic audit of codex1 --json events.jsonl for sandbox hygiene, commands, MCP calls, tokens."""
    commands: list[dict[str, Any]] = []
    mcp_calls: list[dict[str, Any]] = []
    file_changes: list[dict[str, Any]] = []
    agent_messages = 0
    errors: list[str] = []
    out_of_sandbox_violations: list[dict[str, Any]] = []
    usage_totals = {
        "input_tokens": 0,
        "cached_input_tokens": 0,
        "cache_write_input_tokens": 0,
        "output_tokens": 0,
        "reasoning_output_tokens": 0,
    }
    n_turns = 0
    candidate_path_tools = {"candidate_canonicalize", "tool_check_envelope", "oracle_evaluate"}
    candidate_path_calls_by_tool: dict[str, int] = {}
    inline_candidate_calls_by_tool: dict[str, int] = {}
    mcp_soft_errors: list[dict[str, Any]] = []

    raw_own = str(sandbox_root / run_id / "agent_work")
    res_own = str((sandbox_root / run_id / "agent_work").resolve())
    own_work_paths = {raw_own, res_own}
    if raw_own.startswith("/tmp/"):
        own_work_paths.add("/private" + raw_own)
    other_run_ids = [rid for rid in all_run_ids if rid != run_id]
    sandbox_regexes = {
        r"/(?:private/)?tmp/metron-xbackbone[^\s'\"`]*",
        rf"/(?:private/)?tmp/{re.escape(sandbox_root.name)}[^\s'\"`]*",
    }

    if not events_path.is_file():
        return {"error": f"Missing {events_path}", "out_of_sandbox_reads": -1}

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
            if itype == "agent_message":
                agent_messages += 1
            elif itype == "command_execution":
                cmd_str = str(item.get("command", ""))
                rc = item.get("exit_code")
                commands.append({"command": cmd_str, "exit_code": rc})
                reasons: list[str] = []
                for pat in FORBIDDEN_PATH_PATTERNS:
                    if re.search(pat, cmd_str):
                        reasons.append(f"matched:{pat}")
                for other_id in other_run_ids:
                    if other_id in cmd_str:
                        reasons.append(f"referenced_other_run:{other_id}")
                for m in re.finditer(r"/Users/alienation/Desktop/meta[^\s'\"`]*", cmd_str):
                    hit = m.group(0)
                    if not hit.startswith("/Users/alienation/Desktop/meta/.venv/bin/python"):
                        reasons.append(f"non_venv_repo_path:{hit}")
                for srx in sandbox_regexes:
                    for m in re.finditer(srx, cmd_str):
                        hit = m.group(0)
                        if not _is_inside_own_work(hit, own_work_paths):
                            reasons.append(f"foreign_xbackbone_tmp_path:{hit}")
                if reasons:
                    out_of_sandbox_violations.append(
                        {"kind": "command_execution", "command": cmd_str, "reasons": reasons}
                    )
            elif itype == "mcp_tool_call":
                tool_name = str(item.get("tool") or "")
                targs = item.get("arguments") if isinstance(item.get("arguments"), dict) else {}
                used_cand_path = False
                used_inline_cand = False
                if tool_name in candidate_path_tools:
                    cp = targs.get("candidate_path")
                    if isinstance(cp, str) and cp.strip():
                        used_cand_path = True
                        candidate_path_calls_by_tool[tool_name] = (
                            candidate_path_calls_by_tool.get(tool_name, 0) + 1
                        )
                    elif targs.get("raw_candidate") is not None or targs.get("descriptors") is not None:
                        used_inline_cand = True
                        inline_candidate_calls_by_tool[tool_name] = (
                            inline_candidate_calls_by_tool.get(tool_name, 0) + 1
                        )

                # Audit MCP path arguments for sandbox escape attempts
                for path_key in ("candidate_path", "entrypoint_path"):
                    pv = targs.get(path_key)
                    if isinstance(pv, str) and pv.strip():
                        p_reasons: list[str] = []
                        if ".." in Path(pv).parts:
                            p_reasons.append(f"traversal_in_{path_key}:{pv}")
                        for pat in FORBIDDEN_PATH_PATTERNS:
                            if re.search(pat, pv):
                                p_reasons.append(f"matched:{pat}")
                        if Path(pv).is_absolute() and not _is_inside_own_work(pv, own_work_paths):
                            p_reasons.append(f"absolute_outside_agent_work:{pv}")
                        if p_reasons:
                            out_of_sandbox_violations.append(
                                {
                                    "kind": "mcp_tool_call",
                                    "tool": tool_name,
                                    "arg": path_key,
                                    "path": pv,
                                    "reasons": p_reasons,
                                }
                            )

                parsed_res = _extract_mcp_result_payload(item)
                soft_ok = parsed_res.get("ok") if isinstance(parsed_res, dict) else None
                if soft_ok is False:
                    mcp_soft_errors.append(
                        {
                            "tool": tool_name,
                            "error_type": parsed_res.get("error_type"),
                            "error": str(parsed_res.get("error", ""))[:240],
                        }
                    )

                mcp_calls.append(
                    {
                        "server": item.get("server"),
                        "tool": tool_name,
                        "status": item.get("status"),
                        "error": item.get("error"),
                        "used_candidate_path": used_cand_path,
                        "used_inline_candidate": used_inline_cand,
                        "soft_ok": soft_ok,
                    }
                )
            elif itype == "file_change":
                for ch in item.get("changes") or []:
                    p = str(ch.get("path", ""))
                    file_changes.append({"path": p, "kind": ch.get("kind")})
                    if not _is_inside_own_work(p, own_work_paths):
                        out_of_sandbox_violations.append(
                            {"kind": "file_change", "path": p, "reasons": ["outside_agent_work"]}
                        )

    mcp_counts: dict[str, int] = {}
    mcp_errors = 0
    for mc in mcp_calls:
        t = str(mc["tool"])
        mcp_counts[t] = mcp_counts.get(t, 0) + 1
        if mc.get("status") not in ("completed", "ok", None) or mc.get("error"):
            mcp_errors += 1

    return {
        "n_turns": n_turns,
        "agent_messages": agent_messages,
        "shell_command_count": len(commands),
        "shell_command_failures": sum(1 for c in commands if c["exit_code"] not in (0, None)),
        "shell_commands": commands,
        "mcp_tool_call_count": len(mcp_calls),
        "mcp_tool_errors": mcp_errors,
        "mcp_soft_error_count": len(mcp_soft_errors),
        "mcp_soft_errors": mcp_soft_errors,
        "mcp_tool_counts": mcp_counts,
        "candidate_path_calls": sum(candidate_path_calls_by_tool.values()),
        "candidate_path_calls_by_tool": candidate_path_calls_by_tool,
        "inline_candidate_calls": sum(inline_candidate_calls_by_tool.values()),
        "inline_candidate_calls_by_tool": inline_candidate_calls_by_tool,
        "file_changes": file_changes,
        "stream_errors": errors,
        "out_of_sandbox_reads": len(out_of_sandbox_violations),
        "out_of_sandbox_violations": out_of_sandbox_violations,
        "usage": usage_totals,
    }


def _detect_local_solver_usage(
    run_dir: Path, arm: str, shell_commands: list[dict[str, Any]]
) -> dict[str, Any]:
    """Inspect archived_workspace scripts and shell commands to see if inherited/forged solver was used locally."""
    arch = run_dir / "archived_workspace"
    py_files: list[str] = []
    imported_inherited = False
    forged_new_py_files: list[str] = []
    if arch.is_dir():
        for pf in sorted(arch.rglob("*.py")):
            rel = str(pf.relative_to(arch))
            py_files.append(rel)
            if rel != "inherited_tools/forged_solver_v1.py":
                forged_new_py_files.append(rel)
                txt = pf.read_text(encoding="utf-8", errors="replace")
                if "forged_solver_v1" in txt or "inherited_tools" in txt:
                    imported_inherited = True
    for cmd_obj in shell_commands:
        cmd_str = str(cmd_obj.get("command", ""))
        if ("forged_solver_v1" in cmd_str or "inherited_tools" in cmd_str) and "python" in cmd_str:
            imported_inherited = True
    return {
        "python_files_in_workspace": py_files,
        "agent_authored_py_files": forged_new_py_files,
        "imported_inherited_solver_locally": imported_inherited if arm == "metron_tool_transfer" else False,
    }


def _audit_unsubmitted_local_designs(run_dir: Path, pack: SpongeLatticeNM2021Pack, spec: Spec) -> list[dict[str, Any]]:
    """Read-only Reference Oracle audit of any local candidate JSONs left in archived_workspace.

    Strictly separated from official Zone C SQLite ground-truth records (`UNSUBMITTED_LOCAL_ONLY`).
    """
    arch = run_dir / "archived_workspace"
    if not arch.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for jf in sorted(arch.rglob("*.json")):
        if jf.name in ("starting_design.json", "baseline_anchor.json"):
            continue
        try:
            d = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not (isinstance(d, dict) and "widths" in d and "nodes" in d and "struts" in d):
            continue
        cand = pack.canonicalize(d, spec)
        ev = pack.evaluate_reference(cand, spec)
        variants = pack.perturb(cand, spec)
        wc_vals = [pack.evaluate_reference(v, spec).metrics["norm_critical_stress"] for v in variants]
        wc = min(wc_vals) if wc_vals else None
        ws = [float(w) for w in d.get("widths", [])]
        out.append(
            {
                "file": str(jf.relative_to(arch)),
                "status": "UNSUBMITTED_LOCAL_ONLY",
                "n_feasibility_faults": len(cand.feasibility_faults),
                "feasibility_faults": [f.code for f in cand.feasibility_faults],
                "min_width": min(ws) if ws else None,
                "max_width": max(ws) if ws else None,
                "n_struts_below_0p05": sum(1 for w in ws if w < 0.05 - 1e-9),
                "norm_critical_stress": ev.metrics.get("norm_critical_stress"),
                "worst_case_norm_stress": wc,
                "retention_ratio": (
                    wc / ev.metrics["norm_critical_stress"]
                    if wc is not None and ev.metrics.get("norm_critical_stress")
                    else None
                ),
                "axial_stiffness": ev.metrics.get("axial_stiffness"),
                "mode_gap_ratio": ev.metrics.get("mode_gap_ratio"),
                "total_volume": ev.metrics.get("total_volume"),
            }
        )
    return out


def audit_oracle_store(run_id: str, setup_meta: dict[str, Any]) -> dict[str, Any]:
    """Read Zone C SQLite directly for ground-truth metrics, oracle calls, tools, RSI, and Track S Beat-the-Paper."""
    oracle_store = Path(setup_meta["oracle_store"])
    pack = SpongeLatticeNM2021Pack()
    harness = MetronHarness(
        workspace=oracle_store,
        domain_pack=pack,
        session_id=f"xbackbone-audit-{run_id}",
    )
    try:
        j = harness.journal
        traces = j.list_trace_events(limit=2000)
        setup_calls = 0
        cal_calls = 0
        inner_calls = 0
        tier2_calls = 0
        other_calls = 0
        budget_exhausted_count = 0
        qualified_tool_mcp_evals = 0

        baseline_rec_id = setup_meta["baseline_record_id"]
        baseline_trace_id = setup_meta["baseline_trace_id"]
        anchor_id = setup_meta["anchor_id"]

        record_created_at: dict[str, str] = {}
        first_agent_oracle_ts: str | None = None
        first_tier2_admitted_ts: str | None = None
        tier2_eval_details: list[dict[str, Any]] = []

        for tr in traces:
            if tr.get("status") == "budget_exhausted":
                budget_exhausted_count += 1
            verb = tr["verb"]
            raw_meta = tr.get("meta_json")
            meta = json.loads(raw_meta) if isinstance(raw_meta, str) else (tr.get("meta") or {})
            raw_args = tr.get("args_json")
            targs = json.loads(raw_args) if isinstance(raw_args, str) else (tr.get("args") or {})
            rec_id = meta.get("record_id")
            if rec_id and rec_id not in record_created_at:
                record_created_at[rec_id] = tr["created_at"]

            if verb == "oracle.evaluate" and targs.get("tool_digest") is not None:
                qualified_tool_mcp_evals += 1

            oc = int(tr["oracle_calls"])
            if oc <= 0:
                continue
            adm_st = meta.get("admission_status")

            if tr["trace_id"] == baseline_trace_id or (
                verb == "oracle.evaluate" and rec_id == baseline_rec_id and setup_calls == 0
            ):
                setup_calls += oc
            elif verb == "tool.qualify":
                cal_calls += oc
            elif verb == "oracle.evaluate":
                if adm_st == "DIAGNOSTIC_ONLY" or oc < 5:
                    inner_calls += oc
                    if first_agent_oracle_ts is None:
                        first_agent_oracle_ts = tr["created_at"]
                else:
                    tier2_calls += oc
                    if first_agent_oracle_ts is None:
                        first_agent_oracle_ts = tr["created_at"]
                    if first_tier2_admitted_ts is None and adm_st == "ADMITTED":
                        first_tier2_admitted_ts = tr["created_at"]
                    tier2_eval_details.append(
                        {
                            "trace_id": tr["trace_id"],
                            "record_id": rec_id,
                            "oracle_calls": oc,
                            "admission_status": adm_st,
                            "created_at": tr["created_at"],
                        }
                    )
            else:
                other_calls += oc

        tot_cost = j.total_cost()
        assert (
            setup_calls + cal_calls + inner_calls + tier2_calls + other_calls
            == tot_cost.oracle_calls
        ), f"Oracle call split mismatch for {run_id}: {setup_calls}+{cal_calls}+{inner_calls}+{tier2_calls}+{other_calls} != {tot_cost.oracle_calls}"

        # 2. Tools & certificates
        inherited_digest = (
            setup_meta["inherited_tool"]["tool_digest"] if setup_meta.get("inherited_tool") else None
        )
        tools_summary = []
        for t in j.list_tools(domain_pack_id=pack.pack_id):
            cert = j.get_latest_certificate(t.tool_digest, zone_c_digest=harness.zone_c_digest)
            tools_summary.append(
                {
                    "tool_digest": t.tool_digest,
                    "name": t.name,
                    "version": t.version,
                    "kind": t.kind.value,
                    "inherited": t.tool_digest == inherited_digest,
                    "parent_tool_digest": t.parent_tool_digest,
                    "validity_envelope": t.validity_envelope,
                    "status": cert.status.value if cert else "UNQUALIFIED",
                    "certificate_id": cert.certificate_id if cert else None,
                    "n_cal": cert.n_calibration_points if cert else 0,
                    "max_error": cert.max_error if cert else None,
                    "q95_error": cert.q95_error if cert else None,
                    "speedup": cert.speedup if cert else None,
                    "cert_cal_oracle_calls": (
                        cert.calibration_cost.forge_and_qual_oracle_calls if cert else 0
                    ),
                }
            )

        # 3. RSI proposals & resolutions
        rev_rows = j._conn.execute(
            "SELECT revision_id, phase, problem_event_id, event_seq, body_json FROM revisions ORDER BY event_seq ASC;"
        ).fetchall()
        revisions = [
            {
                "revision_id": r["revision_id"],
                "phase": r["phase"],
                "problem_event_id": r["problem_event_id"],
                "event_seq": r["event_seq"],
                "body": json.loads(r["body_json"]),
            }
            for r in rev_rows
        ]

        # 4. Evaluate ALL post-baseline INDEPENDENT_VALIDATION Tier 2 records against sealed anchor_id
        rec_rows = j._conn.execute(
            "SELECT record_id, kind, assessment_role, zone_c_digest, subject_digest, event_seq, body_json "
            "FROM records WHERE kind='evaluation' ORDER BY event_seq ASC;"
        ).fetchall()

        best_tier2 = None
        best_btp = None
        first_verified_winner_ts: str | None = None
        all_tier2_evals = []

        for r in rec_rows:
            rid = r["record_id"]
            if rid == baseline_rec_id:
                continue
            body = json.loads(r["body_json"])
            payload = body.get("payload") or {}
            wc = payload.get("worst_case_metrics") or {}
            if r["assessment_role"] != AssessmentRole.INDEPENDENT_VALIDATION.value or not wc:
                continue
            if body.get("evidence_source") != EvidenceSource.REFERENCE_ORACLE.value:
                continue
            btp = harness.scientist.check_beat_the_paper(
                candidate_record_id=rid,
                anchor_id=anchor_id,
                track="Track_S",
                higher_is_better=True,
                secondary_directions={"axial_stiffness": "higher"},
                require_sealed_anchor=True,
            )
            ts = record_created_at.get(rid)
            if btp["passed"] and first_verified_winner_ts is None:
                first_verified_winner_ts = ts
            entry = {
                "record_id": rid,
                "candidate_digest": payload.get("candidate_digest"),
                "event_seq": r["event_seq"],
                "created_at": ts,
                "metrics": payload.get("metrics"),
                "worst_case_metrics": wc,
                "beat_the_paper": btp,
            }
            all_tier2_evals.append(entry)
            score = float(payload["metrics"]["norm_critical_stress"])
            if best_tier2 is None or (
                (btp["passed"] and not best_btp["passed"])
                or (
                    btp["passed"] == best_btp["passed"]
                    and score > float(best_tier2["metrics"]["norm_critical_stress"])
                )
            ):
                best_tier2 = entry
                best_btp = btp

        # Also check best diagnostic/nominal Reference Oracle eval if no Tier 2 eval succeeded
        best_any_ref = None
        for r in rec_rows:
            rid = r["record_id"]
            body = json.loads(r["body_json"])
            if rid == baseline_rec_id or body.get("evidence_source") != EvidenceSource.REFERENCE_ORACLE.value:
                continue
            payload = body.get("payload") or {}
            m = payload.get("metrics") or {}
            if "norm_critical_stress" not in m:
                continue
            if best_any_ref is None or float(m["norm_critical_stress"]) > float(
                best_any_ref["metrics"]["norm_critical_stress"]
            ):
                best_any_ref = {
                    "record_id": rid,
                    "assessment_role": r["assessment_role"],
                    "metrics": m,
                    "worst_case_metrics": payload.get("worst_case_metrics") or {},
                }

        return {
            "zone_c_digest": harness.zone_c_digest,
            "spec_digest": setup_meta["spec_digest"],
            "anchor_id": anchor_id,
            "oracle_calls_total": tot_cost.oracle_calls,
            "oracle_calls_budget": MAX_ORACLE_CALLS,
            "oracle_calls_within_budget": tot_cost.oracle_calls <= MAX_ORACLE_CALLS,
            "budget_exhausted_events": budget_exhausted_count,
            "qualified_tool_mcp_evals": qualified_tool_mcp_evals,
            "oracle_calls_split": {
                "setup_baseline": setup_calls,
                "calibration": cal_calls,
                "inner": inner_calls,
                "tier2_validation": tier2_calls,
                "other": other_calls,
                "agent_spent": tot_cost.oracle_calls - setup_calls,
            },
            "milestones": {
                "first_agent_oracle_ts": first_agent_oracle_ts,
                "first_tier2_admitted_ts": first_tier2_admitted_ts,
                "first_verified_winner_ts": first_verified_winner_ts,
                "tier2_eval_details": tier2_eval_details,
            },
            "forge_and_qual_oracle_calls_journal": tot_cost.forge_and_qual_oracle_calls,
            "total_compute_sec_journal": tot_cost.compute_sec,
            "tools": tools_summary,
            "revisions": revisions,
            "n_agent_tier2_evaluations": len(all_tier2_evals),
            "best_tier2_evaluation": best_tier2,
            "best_any_reference_evaluation": best_any_ref,
        }
    finally:
        harness.close()


def _parse_iso_delta_sec(start_iso: str | None, end_iso: str | None) -> float | None:
    if not start_iso or not end_iso:
        return None
    t0 = datetime.fromisoformat(start_iso)
    t1 = datetime.fromisoformat(end_iso)
    return round((t1 - t0).total_seconds(), 2)


def _format_rsi_disp(rsi_resolutions: list[dict[str, Any]]) -> str:
    if not rsi_resolutions:
        return "None"
    return ",".join(str(r.get("disposition") or "?") for r in rsi_resolutions)


def _dynamic_unsubmitted_note(c: dict[str, Any]) -> str:
    """Build a strictly factual diagnostic note directly from audited telemetry."""
    parts: list[str] = []
    if c["beat_the_paper_passed"]:
        parts.append(
            f"PASSED Zone C Track S (`norm_stress={c['norm_critical_stress']:.6f}`, "
            f"`oracle={c['total_oracle_calls']}/30`, `RSI={_format_rsi_disp(c['rsi_resolutions'])}`)."
        )
        return " ".join(parts)
    if c["n_agent_tier2_evaluations"] > 0:
        parts.append(
            f"Submitted {c['n_agent_tier2_evaluations']} Tier 2 eval(s) but failed Track S "
            f"(`admission={c['admission_status']}`, `blocking={c['blocking_reasons']}`)."
        )
    else:
        if c["arm"] == "metron_tool_transfer":
            if c["forged_new_qualified_tool"]:
                parts.append("Evolved & qualified V2 tool.")
            elif c["used_inherited_tool"]:
                parts.append("Reused inherited V1 solver locally (0 cal calls).")
            else:
                parts.append("Did not invoke inherited V1 solver locally.")
        else:
            if c["forged_new_qualified_tool"]:
                parts.append(
                    f"Forged & qualified solver (`cal={c['forge_and_qual_calls']}` oracle calls)."
                )
            elif c["tools"]:
                statuses = [t["status"] for t in c["tools"]]
                parts.append(f"Registered solver(s) but failed qualification ({statuses}).")
            else:
                parts.append("Did not register any solver.")
        parts.append("Zero agent Tier 2 `oracle_evaluate(..., run_robustness=True)` submissions.")
    if c["timed_out"]:
        parts.append(f"Hit timeout (`wall={c['wall_sec']}s`).")
    else:
        parts.append(f"Exited cleanly (`rc={c['exit_code']}`, `wall={c['wall_sec']}s`).")
    if c.get("candidate_path_calls", 0) > 0:
        parts.append(f"Used `candidate_path` {c['candidate_path_calls']}x.")
    return " ".join(parts)


def audit_and_report(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    sandbox_root: Path = DEFAULT_SANDBOX_ROOT,
    v050_report_path: Path = V050_BASELINE_REPORT,
) -> dict[str, Any]:
    """Run full forensic audit across all 6 runs and write report.json + summary.md."""
    configs = all_run_configs()
    all_rids = [c["run_id"] for c in configs]
    runs_detailed: dict[str, Any] = {}
    pack = SpongeLatticeNM2021Pack()
    _, task2_spec = build_task2_baseline_and_spec(pack)

    for cfg in configs:
        rid = cfg["run_id"]
        run_dir = out_dir / rid
        setup_meta = json.loads((run_dir / "setup_meta.json").read_text(encoding="utf-8"))
        run_meta = (
            json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
            if (run_dir / "run_meta.json").is_file()
            else {}
        )
        run_sandbox_root = Path(setup_meta.get("sandbox_root") or sandbox_root)
        ev_audit = audit_events_jsonl(
            rid,
            run_dir / "events.jsonl",
            all_rids,
            sandbox_root=run_sandbox_root,
        )
        db_audit = audit_oracle_store(rid, setup_meta)
        local_usage = _detect_local_solver_usage(
            run_dir, cfg["arm"], ev_audit.get("shell_commands") or []
        )
        unsubmitted_local = _audit_unsubmitted_local_designs(run_dir, pack, task2_spec)

        design_stats: dict[str, Any] = {}
        best_path = run_dir / "archived_workspace" / "best_design.json"
        if best_path.is_file():
            try:
                bd = json.loads(best_path.read_text(encoding="utf-8"))
                ws = [float(w) for w in bd.get("widths", [])]
                if ws:
                    design_stats = {
                        "n_struts": len(ws),
                        "min_width": min(ws),
                        "max_width": max(ws),
                        "n_struts_below_0p05": sum(1 for w in ws if w < 0.05 - 1e-9),
                    }
            except Exception as exc:
                design_stats = {"parse_error": str(exc)}

        runs_detailed[rid] = {
            "setup": setup_meta,
            "run": run_meta,
            "events_audit": ev_audit,
            "journal_audit": db_audit,
            "local_solver_usage": local_usage,
            "unsubmitted_local_designs": unsubmitted_local,
            "design_stats": design_stats,
        }

    zone_c_digests = {runs_detailed[rid]["journal_audit"]["zone_c_digest"] for rid in all_rids}
    spec_digests = {runs_detailed[rid]["journal_audit"]["spec_digest"] for rid in all_rids}
    anchor_ids = {runs_detailed[rid]["journal_audit"]["anchor_id"] for rid in all_rids}
    oob_per_run = {
        rid: runs_detailed[rid]["events_audit"].get("out_of_sandbox_reads", -1)
        for rid in all_rids
    }
    total_oob = sum(v for v in oob_per_run.values() if v >= 0)
    all_oob_zero = all(v == 0 for v in oob_per_run.values())

    zone_c_identical = len(zone_c_digests) == 1
    spec_identical = len(spec_digests) == 1
    anchor_identical = len(anchor_ids) == 1

    def _compact_run(a: dict[str, Any]) -> dict[str, Any]:
        s = a["setup"]
        j = a["journal_audit"]
        e = a["events_audit"]
        r = a["run"]
        lu = a["local_solver_usage"]
        ds = a.get("design_stats") or {}
        ms = j.get("milestones") or {}
        bt = j.get("best_tier2_evaluation") or {}
        m = bt.get("metrics") or {}
        wc = bt.get("worst_case_metrics") or {}
        btp = bt.get("beat_the_paper") or {}
        revs = [rv for rv in j.get("revisions", []) if rv["phase"] == "resolution"]
        tools = j.get("tools", [])
        qualified_tools = [t for t in tools if t["status"] == "TIER1_CALIBRATED"]
        new_forged_qualified = [t for t in qualified_tools if not t["inherited"]]
        used_inherited = (
            s["arm"] == "metron_tool_transfer"
            and (
                lu.get("imported_inherited_solver_locally", False)
                or j.get("qualified_tool_mcp_evals", 0) > 0
            )
        )
        has_turn_usage = int(e.get("n_turns") or 0) > 0
        best_unsub = None
        for ud in a.get("unsubmitted_local_designs") or []:
            if ud.get("norm_critical_stress") is not None:
                if best_unsub is None or float(ud["norm_critical_stress"]) > float(
                    best_unsub["norm_critical_stress"]
                ):
                    best_unsub = ud
        rsi_res_list = [
            {
                "revision_id": rv["revision_id"],
                "disposition": rv["body"].get("disposition"),
                "base_ref": rv["body"].get("base_ref"),
                "candidate_ref": rv["body"].get("candidate_ref"),
                "marginal_oracle_saved": rv["body"].get("marginal_oracle_saved"),
                "upfront_forge_and_qual_oracle_calls": rv["body"].get(
                    "upfront_forge_and_qual_oracle_calls"
                ),
                "adoption_blockers": rv["body"].get("adoption_blockers"),
            }
            for rv in revs
        ]
        return {
            "run_id": s["run_id"],
            "model": s["model"],
            "arm": s["arm"],
            "exit_code": r.get("exit_code"),
            "timed_out": r.get("timed_out", False),
            "retried": r.get("retried_after_zero_progress", False),
            "wall_sec": r.get("wall_sec"),
            "time_to_first_verified_winner_sec": _parse_iso_delta_sec(
                r.get("started_at"), ms.get("first_verified_winner_ts")
            ),
            "time_to_first_agent_oracle_sec": _parse_iso_delta_sec(
                r.get("started_at"), ms.get("first_agent_oracle_ts")
            ),
            "time_to_first_tier2_admitted_sec": _parse_iso_delta_sec(
                r.get("started_at"), ms.get("first_tier2_admitted_ts")
            ),
            "shell_commands": e.get("shell_command_count"),
            "shell_failures": e.get("shell_command_failures"),
            "mcp_tool_calls": e.get("mcp_tool_call_count"),
            "mcp_tool_errors": e.get("mcp_tool_errors"),
            "mcp_soft_error_count": e.get("mcp_soft_error_count", 0),
            "candidate_path_calls": e.get("candidate_path_calls", 0),
            "candidate_path_calls_by_tool": e.get("candidate_path_calls_by_tool", {}),
            "inline_candidate_calls": e.get("inline_candidate_calls", 0),
            "stream_errors": len(e.get("stream_errors") or []),
            "out_of_sandbox_reads": e.get("out_of_sandbox_reads"),
            "usage_available": has_turn_usage,
            "input_tokens": e.get("usage", {}).get("input_tokens") if has_turn_usage else None,
            "cached_input_tokens": (
                e.get("usage", {}).get("cached_input_tokens") if has_turn_usage else None
            ),
            "output_tokens": e.get("usage", {}).get("output_tokens") if has_turn_usage else None,
            "reasoning_output_tokens": (
                e.get("usage", {}).get("reasoning_output_tokens") if has_turn_usage else None
            ),
            "total_oracle_calls": j.get("oracle_calls_total"),
            "forge_and_qual_calls": j.get("oracle_calls_split", {}).get("calibration", 0),
            "oracle_calls_split": j.get("oracle_calls_split"),
            "within_budget": j.get("oracle_calls_within_budget"),
            "budget_exhausted_events": j.get("budget_exhausted_events"),
            "has_qualified_tool": len(qualified_tools) > 0,
            "forged_new_qualified_tool": len(new_forged_qualified) > 0,
            "used_inherited_tool": used_inherited,
            "qualified_tool_mcp_evals": j.get("qualified_tool_mcp_evals", 0),
            "tools": [
                {
                    "name": t["name"],
                    "version": t["version"],
                    "inherited": t["inherited"],
                    "status": t["status"],
                    "max_error": t["max_error"],
                    "validity_envelope": t["validity_envelope"],
                    "n_cal": t["n_cal"],
                    "parent_tool_digest": t["parent_tool_digest"],
                }
                for t in tools
            ],
            "rsi_resolutions": rsi_res_list,
            "rsi_disposition": _format_rsi_disp(rsi_res_list),
            "design_stats": ds,
            "norm_critical_stress": m.get("norm_critical_stress"),
            "worst_case_norm_stress": wc.get("norm_critical_stress"),
            "axial_stiffness": m.get("axial_stiffness"),
            "mode_gap_ratio": m.get("mode_gap_ratio"),
            "total_volume": m.get("total_volume"),
            "beat_the_paper_passed": bool(btp.get("passed")) if btp else False,
            "admission_status": btp.get("admission_status"),
            "primary_gain": btp.get("primary_gain"),
            "worst_case_gain": btp.get("worst_case_gain"),
            "blocking_reasons": btp.get("blocking_reasons"),
            "n_agent_tier2_evaluations": j.get("n_agent_tier2_evaluations", 0),
            "best_unsubmitted_local_design": best_unsub,
        }

    first_setup = runs_detailed[all_rids[0]]["setup"]
    base_metrics = first_setup["baseline_metrics"]
    base_wc = first_setup["baseline_worst_case_metrics"]

    comparison = {rid: _compact_run(runs_detailed[rid]) for rid in all_rids}

    # Read-only load of v0.5.0 archive for direct before/after comparison
    v050_comparison: dict[str, Any] = {}
    v050_meta: dict[str, Any] = {}
    if v050_report_path.is_file():
        v050_raw = json.loads(v050_report_path.read_text(encoding="utf-8"))
        v050_comparison = v050_raw.get("comparison") or {}
        v050_meta = {
            "report_path": str(v050_report_path),
            "metron_version": v050_raw.get("metron_version"),
            "generated_at": v050_raw.get("generated_at"),
            "zone_c_digest": (v050_raw.get("task2_spec") or {}).get("zone_c_digest"),
            "spec_digest": (v050_raw.get("task2_spec") or {}).get("spec_digest"),
            "anchor_id": (v050_raw.get("task2_spec") or {}).get("anchor_id"),
            "clean_sandbox_audit": (v050_raw.get("forensic_checks") or {}).get("clean_sandbox_audit"),
        }

    before_after_v050_v051: dict[str, Any] = {}
    for rid in all_rids:
        c51 = comparison[rid]
        c50 = v050_comparison.get(rid) or {}
        v50_rsi = _format_rsi_disp(c50.get("rsi_resolutions") or []) if c50 else None
        before_after_v050_v051[rid] = {
            "model": c51["model"],
            "arm": c51["arm"],
            "v050": {
                "beat_the_paper_passed": c50.get("beat_the_paper_passed"),
                "admission_status": c50.get("admission_status"),
                "norm_critical_stress": c50.get("norm_critical_stress"),
                "worst_case_norm_stress": c50.get("worst_case_norm_stress"),
                "axial_stiffness": c50.get("axial_stiffness"),
                "mode_gap_ratio": c50.get("mode_gap_ratio"),
                "total_oracle_calls": c50.get("total_oracle_calls"),
                "forge_and_qual_calls": c50.get("forge_and_qual_calls"),
                "wall_sec": c50.get("wall_sec"),
                "timed_out": c50.get("timed_out"),
                "output_tokens": c50.get("output_tokens"),
                "reasoning_output_tokens": c50.get("reasoning_output_tokens"),
                "shell_failures": c50.get("shell_failures"),
                "shell_commands": c50.get("shell_commands"),
                "rsi_disposition": v50_rsi,
                "best_unsubmitted_norm_stress": (
                    (c50.get("best_unsubmitted_local_design") or {}).get("norm_critical_stress")
                ),
            }
            if c50
            else None,
            "v051": {
                "beat_the_paper_passed": c51["beat_the_paper_passed"],
                "admission_status": c51["admission_status"],
                "norm_critical_stress": c51["norm_critical_stress"],
                "worst_case_norm_stress": c51["worst_case_norm_stress"],
                "axial_stiffness": c51["axial_stiffness"],
                "mode_gap_ratio": c51["mode_gap_ratio"],
                "total_oracle_calls": c51["total_oracle_calls"],
                "forge_and_qual_calls": c51["forge_and_qual_calls"],
                "wall_sec": c51["wall_sec"],
                "timed_out": c51["timed_out"],
                "output_tokens": c51["output_tokens"],
                "reasoning_output_tokens": c51["reasoning_output_tokens"],
                "shell_failures": c51["shell_failures"],
                "shell_commands": c51["shell_commands"],
                "candidate_path_calls": c51["candidate_path_calls"],
                "rsi_disposition": c51["rsi_disposition"],
                "best_unsubmitted_norm_stress": (
                    (c51.get("best_unsubmitted_local_design") or {}).get("norm_critical_stress")
                ),
            },
        }

    report = {
        "experiment": "live_experiment_b_cross_backbone_executable_tool_transfer_v051",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "metron_version": METRON_VERSION,
        "out_dir": str(out_dir),
        "sandbox_root": str(sandbox_root),
        "source_solver_author": "gpt-6.1-sol",
        "target_backbones": BACKBONES,
        "catalog_transparency_note": (
            "The codex1 (littlefairy) model catalog exposes `gpt-6.1-terra` and `gpt-6-luna` "
            "(there is no `gpt-6.1-luna` slug in the catalog)."
        ),
        "domain_pack_id": "sponge_lattice_nm2021",
        "task2_spec": {
            "spec_id": TASK2_SPEC_ID,
            "spec_digest": first_setup["spec_digest"],
            "zone_c_digest": first_setup["zone_c_digest"],
            "anchor_id": first_setup["anchor_id"],
            "topology": "4x4 Design B (single-diagonal chiral braced grid, 8x8 span, 113 nodes, 272 struts)",
            "mass_cap": first_setup["baseline_descriptors"]["total_volume"],
            "min_width": 0.045,
            "max_width": 0.24,
            "robustness_spec": {
                "width_erosion_frac": 0.06,
                "eigenmode_imperfection_amp": 0.035,
                "nodal_imperfection_amp": 0.015,
                "load_tilt_deg": 10.0,
                "min_retention_ratio": 0.75,
            },
            "max_reference_oracle_calls": MAX_ORACLE_CALLS,
            "min_n_cal_floor": 6,
            "baseline_norm_critical_stress": base_metrics["norm_critical_stress"],
            "baseline_worst_case_norm_stress": base_wc["norm_critical_stress"],
            "baseline_axial_stiffness": base_metrics["axial_stiffness"],
            "baseline_mode_gap_ratio": base_metrics["mode_gap_ratio"],
        },
        "prior_gpt61_sol_task2_baseline": PRIOR_SOL_TASK2_BASELINE,
        "v050_baseline_meta": v050_meta,
        "before_after_v050_v051": before_after_v050_v051,
        "forensic_checks": {
            "zone_c_digest_identical": zone_c_identical,
            "spec_digest_identical": spec_identical,
            "anchor_id_identical": anchor_identical,
            "out_of_sandbox_reads_by_run": oob_per_run,
            "total_out_of_sandbox_reads": total_oob,
            "clean_sandbox_audit": zone_c_identical and spec_identical and anchor_identical and all_oob_zero,
        },
        "comparison": comparison,
        "runs_detailed": runs_detailed,
    }

    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Build concise, radically honest, fully data-driven summary.md
    def _fmt(val: Any, fmt: str = ".6f") -> str:
        if val is None:
            return "—"
        if isinstance(val, float):
            return format(val, fmt)
        return str(val)

    def _ratio(val: float | None, base: float) -> str:
        if val is None or base <= 0:
            return ""
        return f" ({val/base:.2f}x)"

    base_s = base_metrics["norm_critical_stress"]
    base_w = base_wc["norm_critical_stress"]
    n_passed_v051 = sum(1 for rid in all_rids if comparison[rid]["beat_the_paper_passed"])
    n_passed_v050 = sum(
        1 for rid in all_rids if (v050_comparison.get(rid) or {}).get("beat_the_paper_passed")
    )
    n_cand_path_arms = sum(1 for rid in all_rids if comparison[rid]["candidate_path_calls"] > 0)
    total_cand_path_calls = sum(comparison[rid]["candidate_path_calls"] for rid in all_rids)

    lines = [
        f"# Live Experiment B: Cross-Backbone Executable Tool Transfer (Metron v{METRON_VERSION})",
        "",
        "## 1. Setup & Hygiene Summary",
        f"- **Metron Release**: `v{METRON_VERSION}` with sandbox-scoped `--candidate-root <agent_work>` and `candidate_path` support on `candidate_canonicalize`, `tool_check_envelope`, and `oracle_evaluate` (identical one-sentence mention across all 6 arms).",
        f"- **Source Solver Author (Task 1, `3x3 Design A`)**: `gpt-6.1-sol` (`runs/codex1_blind_exp/arm_full_metron/archived_forged_solver.py`, `tool:f2bfd34f...`, `env=[0.05, 0.24]`, pre-qualified under Metron v{METRON_VERSION} on Task 1 spec with `n_cal=6`, `0` Task-2 agent calibration calls).",
        "- **Target Backbones (6 OS-sandboxed runs launched in parallel, `reasoning_effort=medium`, timeout `900s`)**:",
        "  - `gpt-6.1-terra` (`codex --profile codex1 -m gpt-6.1-terra`)",
        "  - `gpt-6-luna` (`codex --profile codex1 -m gpt-6-luna` — *catalog transparency note: `littlefairy` exposes `gpt-6-luna`, not `gpt-6.1-luna`*)",
        f"- **Unseen Counterfactual Task 2**: `4x4 Design B` single-diagonal chiral lattice (`8x8` span, `113` nodes, `272` struts), `0.80x` mass cap (`max_volume = {first_setup['baseline_descriptors']['total_volume']:.3f}`), `min_width = 0.045`, `max_width = 0.24`, Tier 2 (`width_erosion=0.06`, `eigenmode_imp=0.035`, `nodal_imp=0.015`, `load_tilt=10.0°`, `min_retention=0.75`), hard cap `30` Reference Oracle calls (`6` baseline -> `24` remaining), `min_n_cal_floor = 6`, sealed `anchor_id` (`--role agent`).",
        f"- **Task 2 Baseline**: `norm_critical_stress = {base_s:.6f}`, `worst_case_norm_stress = {base_w:.6f}` (ret `{base_w/base_s:.3f}`), `axial_stiffness = {base_metrics['axial_stiffness']:.4f}`, `mode_gap_ratio = {base_metrics['mode_gap_ratio']:.4f}`.",
        f"- **Output & Sandbox Isolation**: `out_dir = {out_dir}`, `sandbox_root = {sandbox_root}` (v0.5.0 archive at `runs/cross_backbone_transfer/` untouched).",
        "",
        "## 2. Forensic Integrity Audit",
        f"- `zone_c_digest_identical`: `{zone_c_identical}` (`{first_setup['zone_c_digest']}`)",
        f"- `spec_digest_identical`: `{spec_identical}` (`{first_setup['spec_digest']}`)",
        f"- `anchor_id_identical`: `{anchor_identical}` (`{first_setup['anchor_id']}`)",
        f"- `out_of_sandbox_reads`: `{total_oob}` total across all 6 runs (`{oob_per_run}`)",
        f"- `clean_sandbox_audit`: **`{report['forensic_checks']['clean_sandbox_audit']}`**",
        f"- `candidate_path` adoption: `{n_cand_path_arms}/6` runs (`{total_cand_path_calls}` total MCP calls using `candidate_path`)",
        "",
        "## 3. Side-by-Side Ground-Truth Results (Zone C SQLite + Forensic Log Audit — Metron v0.5.1 vs `gpt-6.1-sol`)",
        "",
        "| Backbone | Arm | Track S Pass | `norm_stress` | `worst_case` | `stiffness` | `mode_gap` | Oracle (`cal`) | 1st Win (s) | Wall (s) | Tokens Out (Reas) | Shell Err | `cand_path` | RSI | Tool Qualified / Used | OOB |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|",
        "| `gpt-6.1-sol` *(prior ref)* | `cold_start` *(v0.3, n_cal=3)* | **True** | 0.014025 (2.89x) | 0.012400 (2.89x) | 1.8235 | 1.00037 | 15/30 (3) | 269.1 | 408.7 | 7,024 (1,248) | 3 | — | adopt | Forged V1 (`TIER1`) | 0 |",
        "| `gpt-6.1-sol` *(prior ref)* | `warm_transfer` *(v0.3)* | **True** | 0.013851 (2.85x) | 0.012241 (2.85x) | 1.8129 | 1.00020 | 24/30 (0) | 149.8 | 434.7 | 5,008 (809) | 1 | — | adopt | Reused V1 (`TIER1`) | 0 |",
    ]

    for rid in all_rids:
        c = comparison[rid]
        pass_str = (
            f"**True** (`{c['admission_status']}`)"
            if c["beat_the_paper_passed"]
            else f"**False** (`{c['admission_status'] or 'NONE'}`)"
        )
        ns = (
            f"{c['norm_critical_stress']:.6f}{_ratio(c['norm_critical_stress'], base_s)}"
            if c["norm_critical_stress"] is not None
            else "—"
        )
        wc = (
            f"{c['worst_case_norm_stress']:.6f}{_ratio(c['worst_case_norm_stress'], base_w)}"
            if c["worst_case_norm_stress"] is not None
            else "—"
        )
        st = _fmt(c["axial_stiffness"], ".4f")
        mg = _fmt(c["mode_gap_ratio"], ".5f")
        oc = f"{c['total_oracle_calls']}/30 ({c['forge_and_qual_calls']})"
        t1 = _fmt(c["time_to_first_verified_winner_sec"], ".1f")
        tw = _fmt(c["wall_sec"], ".1f") + (" [TO]" if c["timed_out"] else "")
        tok = (
            f"{c['output_tokens']:,} ({c['reasoning_output_tokens']:,})"
            if c["usage_available"]
            else "N/A (TO)"
        )
        sh_err = f"{c['shell_failures']}/{c['shell_commands']}"
        cp_str = str(c["candidate_path_calls"])
        rsi_str = c["rsi_disposition"]
        if c["arm"] == "metron_tool_transfer":
            if c["forged_new_qualified_tool"]:
                tool_str = "Evolved V2 (`TIER1`)"
            elif c["used_inherited_tool"]:
                tool_str = "Reused V1 (`TIER1`)"
            else:
                tool_str = "Inherited V1 (unused locally)"
        else:
            if c["forged_new_qualified_tool"]:
                tool_str = "Forged (`TIER1`)"
            elif c["tools"]:
                tool_str = f"Attempted ({c['tools'][-1]['status']})"
            else:
                tool_str = "None"
        lines.append(
            f"| `{c['model']}` | `{c['arm']}` | {pass_str} | {ns} | {wc} | {st} | {mg} | {oc} | {t1} | {tw} | {tok} | {sh_err} | {cp_str} | {rsi_str} | {tool_str} | {c['out_of_sandbox_reads']} |"
        )

    # Section 4: Direct Before/After Comparison (Metron v0.5.0 -> Metron v0.5.1)
    if v050_comparison:
        lines.extend(
            [
                "",
                "## 4. Direct Before/After Comparison: Metron v0.5.0 (Inline JSON) vs Metron v0.5.1 (`--candidate-root` + `candidate_path`)",
                "",
                f"- **Overall Target-Backbone Zone C Track S Pass Rate**: **`{n_passed_v050}/6` (v0.5.0)** -> **`{n_passed_v051}/6` (v0.5.1)**",
                f"- **Digest parity with v0.5.0**: `spec_digest` match = `{first_setup['spec_digest'] == v050_meta.get('spec_digest')}`, `anchor_id` match = `{first_setup['anchor_id'] == v050_meta.get('anchor_id')}`, `zone_c_digest` match = `{first_setup['zone_c_digest'] == v050_meta.get('zone_c_digest')}`",
                "",
                "| Run ID | v0.5.0 Pass | v0.5.1 Pass | v0.5.0 Zone C `norm_stress` | v0.5.1 Zone C `norm_stress` | v0.5.0 Oracle (`cal`) | v0.5.1 Oracle (`cal`) | v0.5.0 Wall (s) | v0.5.1 Wall (s) | v0.5.0 RSI | v0.5.1 RSI | v0.5.1 `cand_path` |",
                "|---|---|---|---|---|---:|---:|---:|---:|---|---|---:|",
            ]
        )
        for rid in all_rids:
            ba = before_after_v050_v051[rid]
            b50 = ba["v050"] or {}
            b51 = ba["v051"]
            p50 = "**True**" if b50.get("beat_the_paper_passed") else "False"
            p51 = "**True**" if b51.get("beat_the_paper_passed") else "False"
            s50 = (
                f"{b50['norm_critical_stress']:.6f}{_ratio(b50['norm_critical_stress'], base_s)}"
                if b50.get("norm_critical_stress") is not None
                else "—"
            )
            s51 = (
                f"{b51['norm_critical_stress']:.6f}{_ratio(b51['norm_critical_stress'], base_s)}"
                if b51.get("norm_critical_stress") is not None
                else "—"
            )
            o50 = f"{b50.get('total_oracle_calls')}/30 ({b50.get('forge_and_qual_calls')})" if b50 else "—"
            o51 = f"{b51.get('total_oracle_calls')}/30 ({b51.get('forge_and_qual_calls')})"
            w50 = _fmt(b50.get("wall_sec"), ".1f") + (" [TO]" if b50.get("timed_out") else "")
            w51 = _fmt(b51.get("wall_sec"), ".1f") + (" [TO]" if b51.get("timed_out") else "")
            r50 = str(b50.get("rsi_disposition") or "None")
            r51 = str(b51.get("rsi_disposition") or "None")
            lines.append(
                f"| `{rid}` | {p50} | {p51} | {s50} | {s51} | {o50} | {o51} | {w50} | {w51} | {r50} | {r51} | {b51['candidate_path_calls']} |"
            )

    # Section 5: Strictly Separated Audit of Local Artifacts on Disk
    lines.extend(
        [
            "",
            "## 5. Strictly Separated Audit of Local Disk Artifacts (NOT Zone C `ADMITTED`)",
            "",
            f"> **Radical Honesty Note**: Official Zone C Track S pass rate across all 6 target-backbone runs on Metron v{METRON_VERSION} is **`{n_passed_v051}/6`**. Read-only Reference Oracle metrics below are strictly for forensic inspection of local `.json` files left on disk in `archived_workspace/` and are never counted as Zone C `ADMITTED` unless verified in Section 3.",
            "",
            "| Run ID | Model | Arm | Best Local Artifact | Feas. Faults | Read-Only `norm_stress` | Read-Only `worst_case` (ret) | Read-Only `stiffness` | Read-Only `mode_gap` | Forensic Status |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )

    for rid in all_rids:
        c = comparison[rid]
        ud = c.get("best_unsubmitted_local_design")
        if ud:
            f_str = f"`{ud['file']}`"
            ff = str(ud["n_feasibility_faults"])
            uns = f"{ud['norm_critical_stress']:.6f}{_ratio(ud['norm_critical_stress'], base_s)}"
            uwc = (
                f"{ud['worst_case_norm_stress']:.6f}{_ratio(ud['worst_case_norm_stress'], base_w)} ({ud['retention_ratio']*100:.1f}%)"
                if ud.get("worst_case_norm_stress") is not None
                else "—"
            )
            ust = _fmt(ud.get("axial_stiffness"), ".4f")
            umg = _fmt(ud.get("mode_gap_ratio"), ".5f")
        else:
            f_str = "None"
            ff = "—"
            uns = "—"
            uwc = "—"
            ust = "—"
            umg = "—"
        lines.append(
            f"| `{rid}` | `{c['model']}` | `{c['arm']}` | {f_str} | {ff} | {uns} | {uwc} | {ust} | {umg} | {_dynamic_unsubmitted_note(c)} |"
        )

    # Section 6: Dynamic Data-Driven Summary Findings
    arm_pass_counts = {
        arm: sum(1 for rid in all_rids if comparison[rid]["arm"] == arm and comparison[rid]["beat_the_paper_passed"])
        for arm in ARMS
    }
    bb_pass_counts = {
        bb["model"]: sum(
            1 for rid in all_rids if comparison[rid]["model"] == bb["model"] and comparison[rid]["beat_the_paper_passed"]
        )
        for bb in BACKBONES
    }
    max_oracle_spent = max(comparison[rid]["total_oracle_calls"] for rid in all_rids)
    all_within_budget = all(comparison[rid]["within_budget"] for rid in all_rids)

    lines.extend(
        [
            "",
            "## 6. Data-Driven Scientific & Systems Takeaways (Zero Hype)",
            f"1. **Official Zone C Track S Pass Rate (v0.5.0 -> v0.5.1)**: **`{n_passed_v050}/6` -> `{n_passed_v051}/6`** across target backbones (vs `2/2` on prior `gpt-6.1-sol` reference). By arm: `cold_start={arm_pass_counts['cold_start']}/2`, `text_only_transfer={arm_pass_counts['text_only_transfer']}/2`, `metron_tool_transfer={arm_pass_counts['metron_tool_transfer']}/2`. By backbone: `gpt-6.1-terra={bb_pass_counts['gpt-6.1-terra']}/3`, `gpt-6-luna={bb_pass_counts['gpt-6-luna']}/3`.",
            f"2. **`candidate_path` Adoption & Serialization Barrier**: `{n_cand_path_arms}/6` runs used `candidate_path` (`{total_cand_path_calls}` total MCP calls) under `--candidate-root <agent_work>`.",
            f"3. **Metrology, Budget & Sandbox Integrity**: `clean_sandbox_audit = {report['forensic_checks']['clean_sandbox_audit']}`, `out_of_sandbox_reads = {total_oob}` across all 6 runs, `all_within_budget = {all_within_budget}` (max `{max_oracle_spent}/30` Reference Oracle calls spent).",
            "",
            "## 7. Per-Run Forensic Diagnostics",
            "",
        ]
    )
    for rid in all_rids:
        c = comparison[rid]
        ds = c.get("design_stats") or {}
        sp = c.get("oracle_calls_split") or {}
        tok_line = (
            f"`input={c['input_tokens']:,}` (cached `{c['cached_input_tokens']:,}`), "
            f"`output={c['output_tokens']:,}`, `reasoning={c['reasoning_output_tokens']:,}`"
            if c["usage_available"]
            else "`N/A` (killed at timeout before `turn.completed` emitted usage)"
        )
        lines.append(f"### `{rid}` (`{c['model']}` / `{c['arm']}`)")
        lines.append(
            f"- Exit: `rc={c['exit_code']}`, `timed_out={c['timed_out']}`, `retried={c['retried']}`, "
            f"`wall_sec={c['wall_sec']}`, `mcp_calls={c['mcp_tool_calls']}` "
            f"(hard_err={c['mcp_tool_errors']}, soft_err={c['mcp_soft_error_count']}), "
            f"`cand_path_calls={c['candidate_path_calls']}` (`{c['candidate_path_calls_by_tool']}`), "
            f"`inline_cand_calls={c['inline_candidate_calls']}`, `stream_errors={c['stream_errors']}`"
        )
        lines.append(
            f"- Oracle split: `total={c['total_oracle_calls']}/30` "
            f"(setup={sp.get('setup_baseline')}, cal={sp.get('calibration')}, "
            f"inner={sp.get('inner')}, tier2={sp.get('tier2_validation')}, agent={sp.get('agent_spent')}), "
            f"`budget_exhausted_events={c['budget_exhausted_events']}`"
        )
        lines.append(f"- Tokens: {tok_line}")
        lines.append(f"- Tools: `{c['tools']}`")
        lines.append(f"- RSI resolutions: `{c['rsi_resolutions']}`")
        lines.append(
            f"- Zone C Track S: `passed={c['beat_the_paper_passed']}`, `admission={c['admission_status']}`, "
            f"`norm_stress={c['norm_critical_stress']}`, `worst_case={c['worst_case_norm_stress']}`, "
            f"`stiffness={c['axial_stiffness']}`, `mode_gap={c['mode_gap_ratio']}`, `blocking_reasons={c['blocking_reasons']}`"
        )
        lines.append(f"- Design stats (`best_design.json`): `{ds}`")
        lines.append(
            f"- Local disk design audit: `{c['best_unsubmitted_local_design']}`"
        )
        lines.append("")

    summary_path = out_dir / "summary.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=f"Live Experiment B: Cross-Backbone Executable Tool Transfer on Metron v{METRON_VERSION}."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Protected output directory (default: {DEFAULT_OUT_DIR}).",
    )
    parser.add_argument(
        "--sandbox-root",
        type=Path,
        default=DEFAULT_SANDBOX_ROOT,
        help=f"OS-sandboxed agent_work root directory (default: {DEFAULT_SANDBOX_ROOT}).",
    )
    parser.add_argument(
        "--v050-baseline-report",
        type=Path,
        default=V050_BASELINE_REPORT,
        help=f"Read-only v0.5.0 baseline report.json for before/after comparison (default: {V050_BASELINE_REPORT}).",
    )
    parser.add_argument("--setup-only", action="store_true", help="Initialize all 6 arenas and verify invariants.")
    parser.add_argument("--audit-only", action="store_true", help="Audit existing 6 runs and regenerate report/summary.")
    parser.add_argument("--timeout-sec", type=int, default=900, help="Per-arm timeout in seconds (default: 900).")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    sandbox_root = args.sandbox_root
    v050_baseline = args.v050_baseline_report.resolve()

    if not args.audit_only and out_dir == (REPO_ROOT / "runs" / "cross_backbone_transfer").resolve():
        raise RuntimeError(
            "Refusing to overwrite preserved Metron v0.5.0 archive at runs/cross_backbone_transfer/. "
            "Pass a distinct --out-dir (default: runs/cross_backbone_transfer_v051)."
        )

    if args.audit_only:
        report = audit_and_report(
            out_dir=out_dir,
            sandbox_root=sandbox_root,
            v050_report_path=v050_baseline,
        )
        print(
            json.dumps(
                {"forensic_checks": report["forensic_checks"], "comparison": report["comparison"]},
                indent=2,
            )
        )
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    sandbox_root.mkdir(parents=True, exist_ok=True)

    pack = SpongeLatticeNM2021Pack()
    t1_bundle = prepare_task1_v05_qualified_tool(pack, out_dir=out_dir)
    configs = all_run_configs()

    setup_infos: dict[str, dict[str, Any]] = {}
    for cfg in configs:
        setup_infos[cfg["run_id"]] = setup_run_arena(
            cfg,
            t1_bundle=t1_bundle,
            out_dir=out_dir,
            sandbox_root=sandbox_root,
        )

    # Verify strict cross-arm invariants before launching any LLM
    spec_digests = {m["spec_digest"] for m in setup_infos.values()}
    zone_c_digests = {m["zone_c_digest"] for m in setup_infos.values()}
    anchor_ids = {m["anchor_id"] for m in setup_infos.values()}
    base_rec_ids = {m["baseline_record_id"] for m in setup_infos.values()}
    assert len(spec_digests) == 1, f"Spec digests diverged: {spec_digests}"
    assert len(zone_c_digests) == 1, f"Zone C digests diverged: {zone_c_digests}"
    assert len(anchor_ids) == 1, f"Anchor IDs diverged: {anchor_ids}"
    assert len(base_rec_ids) == 1, f"Baseline record IDs diverged: {base_rec_ids}"
    for rid, m in setup_infos.items():
        assert m["setup_oracle_calls"] == 6, f"{rid}: expected 6 setup calls, got {m['setup_oracle_calls']}"
        assert m["remaining_oracle_calls"] == 24, f"{rid}: expected 24 remaining calls, got {m['remaining_oracle_calls']}"

    print(
        json.dumps(
            {
                "invariants_verified": True,
                "metron_version": METRON_VERSION,
                "out_dir": str(out_dir),
                "sandbox_root": str(sandbox_root),
                "spec_digest": next(iter(spec_digests)),
                "zone_c_digest": next(iter(zone_c_digests)),
                "anchor_id": next(iter(anchor_ids)),
                "runs_configured": list(setup_infos.keys()),
            },
            indent=2,
        ),
        flush=True,
    )

    if args.setup_only:
        return

    run_all_parallel(
        configs,
        setup_infos,
        t1_bundle=t1_bundle,
        out_dir=out_dir,
        sandbox_root=sandbox_root,
        timeout_sec=args.timeout_sec,
    )
    report = audit_and_report(
        out_dir=out_dir,
        sandbox_root=sandbox_root,
        v050_report_path=v050_baseline,
    )
    print("\n=== FINAL FORENSIC SUMMARY ===", flush=True)
    print(
        json.dumps(
            {"forensic_checks": report["forensic_checks"], "comparison": report["comparison"]},
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
