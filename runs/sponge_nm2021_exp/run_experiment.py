"""End-to-End Pilot DomainPack #2 Experiment: Fernandes et al., Nature Materials 2021.

Runs on top of the domain-agnostic Metron harness (`MetronHarness`) with
`SpongeLatticeNM2021Pack`:
  1. Iron Law 1 Reproduction Calibration Gate (Designs A-D vs published Data/Fig2 & Data/Fig3)
  2. Self-Forged Differentiable Buckling-Sensitivity Tool Registration & Tier 0/1 Qualification
  3. Freeze-Chronology Bounded RSI Cycle (baseline random search vs adjoint multi-mode optimizer)
  4. Track S Strict-Parity Beat-the-Paper 5-Rule Verification (Zero Waiver, Nominal + Worst-Case
     Perturbed Buckling Load + Non-Degraded Axial Stiffness)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# Ensure forged tool is importable for the optimization driver
EXP_DIR = Path(__file__).resolve().parent
FORGED_TOOLS_DIR = EXP_DIR / "forged_tools"
if str(FORGED_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(FORGED_TOOLS_DIR))

from adjoint_buckling_solver import optimize_track_s_multimode  # noqa: E402

from metron.core.harness import MetronHarness  # noqa: E402
from metron.core.rsi import PairedOutcome  # noqa: E402
from metron.core.scientist import PaperBaselineAnchor  # noqa: E402
from metron.core.types import (  # noqa: E402
    AssessmentRole,
    CostVector,
    EvidenceSource,
    Spec,
    ToolKind,
)
from metron.domains.sponge_lattice_nm2021 import (  # noqa: E402
    PUBLISHED_NM2021_DATA,
    SpongeLatticeNM2021Pack,
    build_paper_design,
    compute_total_volume,
)


def _baseline_random_search(
    harness: MetronHarness,
    template: dict[str, Any],
    spec_digest: str,
    max_volume: float,
    min_width: float,
    max_width: float,
    n_trials: int = 16,
    seed: int = 2021,
) -> tuple[dict[str, Any], dict[str, Any], int, float]:
    """Derivative-free baseline search directly querying the Reference Oracle."""
    rng = np.random.default_rng(seed)
    nodes = np.asarray(template["nodes"], dtype=np.float64)
    struts = np.asarray(template["struts"], dtype=np.int64)
    depth = float(template["depth"])
    roles = template["roles"]
    L_e = np.hypot(
        nodes[struts[:, 1], 0] - nodes[struts[:, 0], 0],
        nodes[struts[:, 1], 1] - nodes[struts[:, 0], 1],
    )
    vol_w = L_e * depth

    best_raw = template
    best_ev: dict[str, Any] | None = None
    total_calls = 0
    total_sec = 0.0

    for _ in range(n_trials):
        rmap = {
            "perimeter_v": float(rng.uniform(0.14, max_width)),
            "perimeter_h": float(rng.uniform(min_width, 0.16)),
            "grid_v": float(rng.uniform(0.08, 0.18)),
            "grid_h": float(rng.uniform(min_width, 0.12)),
            "diagonal": float(rng.uniform(min_width, 0.10)),
        }
        w = np.array([rmap[r] for r in roles], dtype=np.float64)
        # Scale down excess above min_width to satisfy exact volume cap
        base_vol = float(np.dot(vol_w, np.full_like(w, min_width)))
        excess = w - min_width
        excess_vol = float(np.dot(vol_w, excess))
        if base_vol + excess_vol > max_volume:
            scale = max(0.0, (max_volume * (1.0 - 1e-8) - base_vol) / max(excess_vol, 1e-12))
            w = min_width + excess * scale
        w = np.clip(w, min_width, max_width)
        raw = {**template, "design_name": "Baseline_RandomSearch", "widths": w.tolist()}
        cand, _ = harness.candidate_canonicalize(raw_candidate=raw, spec_digest=spec_digest)
        ev, _ = harness.oracle_evaluate(
            candidate=cand,
            spec_digest=spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=False,
        )
        total_calls += int(ev["cost"]["oracle_calls"])
        total_sec += float(ev["cost"]["compute_sec"])
        if best_ev is None or ev["metrics"]["norm_critical_stress"] > best_ev["metrics"]["norm_critical_stress"]:
            best_ev = ev
            best_raw = raw

    assert best_ev is not None
    return best_raw, best_ev, total_calls, total_sec


def run_experiment(workspace: Path | None = None) -> dict[str, Any]:
    ws = workspace or (EXP_DIR / "workspace")
    if ws.exists():
        # Fresh sqlite journal for deterministic reproducible runs
        db = ws / "metron_journal.sqlite"
        if db.exists():
            db.unlink()

    pack = SpongeLatticeNM2021Pack()
    harness = MetronHarness(workspace=ws, domain_pack=pack, session_id="sponge-nm2021-exp")
    try:
        # ------------------------------------------------------------------
        # 1. Build Paper Designs A-D & Initialize Strict-Parity Track S Spec
        # ------------------------------------------------------------------
        design_a = build_paper_design("A", n_cells=3, n_subdiv=2)
        vol_a = compute_total_volume(
            design_a["nodes"], design_a["struts"], design_a["widths"], design_a["depth"]
        )

        spec = Spec(
            spec_id="sponge-nm2021-track-s",
            domain_pack_id=SpongeLatticeNM2021Pack.PACK_ID,
            title="Fernandes et al. (Nature Materials 2021) Track S Buckling Robustness",
            objectives={
                "primary": {"name": "norm_critical_stress", "direction": "higher"},
                "template_topology": build_paper_design("A", n_cells=2, n_subdiv=2),
            },
            constraints={
                "max_volume": {
                    "value": vol_a,
                    "source": EvidenceSource.LITERATURE.value,
                    "citation": "Fernandes et al., Nature Materials 2021, Fig. 2 Design A equal-mass cap",
                },
                "min_width": {
                    "value": 0.05,
                    "source": EvidenceSource.LITERATURE.value,
                    "citation": "Design A diagonal strut width DD/2 = 0.05",
                },
                "max_width": {
                    "value": 0.24,
                    "source": EvidenceSource.DOMAIN_HARD_RULE.value,
                },
                "max_span_x": {
                    "value": 6.0,
                    "source": EvidenceSource.LITERATURE.value,
                },
                "max_span_y": {
                    "value": 6.0,
                    "source": EvidenceSource.LITERATURE.value,
                },
            },
            robustness_spec={
                "width_erosion_frac": 0.05,
                "eigenmode_imperfection_amp": 0.02,
                "nodal_imperfection_amp": 0.01,
                "load_tilt_deg": 5.0,
                "min_retention_ratio": 0.70,
            },
            budget_limits={"max_reference_oracle_calls": 100},
        )
        sealed_spec, _ = harness.spec_init(spec)

        # ------------------------------------------------------------------
        # 2. Iron Law 1: Reproduction Calibration Gate on Designs A, B, C, D
        # ------------------------------------------------------------------
        repro_table: dict[str, dict[str, float]] = {}
        ev_design_a: dict[str, Any] | None = None
        for d_name in ("A", "B", "C", "D"):
            raw = build_paper_design(d_name, n_cells=3, n_subdiv=2)
            cand, _ = harness.candidate_canonicalize(
                raw_candidate=raw, spec_digest=sealed_spec.spec_digest
            )
            ev, _ = harness.oracle_evaluate(
                candidate=cand,
                spec_digest=sealed_spec.spec_digest,
                assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                run_robustness=(d_name == "A"),
            )
            pub = PUBLISHED_NM2021_DATA[d_name]
            oracle_sig = ev["metrics"]["norm_critical_stress"]
            oracle_mod = ev["metrics"]["norm_effective_modulus"]
            repro_table[d_name] = {
                "oracle_critical_buckling_load": ev["metrics"]["critical_buckling_load"],
                "oracle_norm_critical_stress": oracle_sig,
                "published_fig2_fea_peak": pub["fig2_fea_peak_norm_stress"],
                "rel_diff_vs_fig2": abs(oracle_sig - pub["fig2_fea_peak_norm_stress"])
                / pub["fig2_fea_peak_norm_stress"],
                "published_fig3d_linear_buckling": pub["fig3d_theta0_norm_buckling"],
                "rel_diff_vs_fig3d": abs(oracle_sig - pub["fig3d_theta0_norm_buckling"])
                / pub["fig3d_theta0_norm_buckling"],
                "oracle_norm_effective_modulus": oracle_mod,
                "published_fig3a_modulus": pub["fig3a_theta0_norm_modulus"],
                "oracle_axial_stiffness": ev["metrics"]["axial_stiffness"],
                "mode_gap_ratio": ev["metrics"]["mode_gap_ratio"],
                "total_volume": ev["metrics"]["total_volume"],
            }
            if d_name == "A":
                ev_design_a = ev
                repro_table["A"]["worst_case_norm_critical_stress"] = ev["worst_case_metrics"][
                    "norm_critical_stress"
                ]

        assert ev_design_a is not None

        # ------------------------------------------------------------------
        # 3. Baseline Derivative-Free Search (pre-RSI episodic trace event)
        # ------------------------------------------------------------------
        _, base_ev, base_calls, base_sec = _baseline_random_search(
            harness,
            design_a,
            sealed_spec.spec_digest,
            max_volume=vol_a,
            min_width=0.05,
            max_width=0.24,
            n_trials=16,
            seed=2021,
        )
        traces, problem_trace_id = harness.trace_inspect(limit=5)
        assert traces, "Expected non-empty episodic trace."

        # ------------------------------------------------------------------
        # 4. Self-Tooling: Register & Qualify Differentiable Buckling Solver
        # ------------------------------------------------------------------
        tool_path = FORGED_TOOLS_DIR / "adjoint_buckling_solver.py"
        tool_rec, _ = harness.tool_register(
            name="adjoint_buckling_solver",
            version="v1",
            kind=ToolKind.DIFFERENTIABLE_SOLVER,
            entrypoint_path=tool_path,
            callable_name="solve_buckling_fast",
            validity_envelope={"min_width": [0.04, 0.25], "max_width": [0.04, 0.25]},
            description="Vectorized sparse 2D Euler-Bernoulli buckling solver with exact adjoint sensitivities.",
        )
        cert, _ = harness.tool_qualify(
            tool_digest=tool_rec.tool_digest,
            spec_digest=sealed_spec.spec_digest,
            run_tier1=True,
            n_cal=6,
            max_allowed_error=0.05,
            seed=20261126,
            grad_callable_name="grad_buckling",
        )
        assert cert.status.value == "TIER1_CALIBRATED", f"Qualification failed: {cert}"

        # ------------------------------------------------------------------
        # 5. Freeze-Chronology Bounded RSI Proposal -> Post-Freeze Trial -> Adopt
        # ------------------------------------------------------------------
        prop, _ = harness.rsi_propose_revision(
            problem_event_id=problem_trace_id,
            base_ref="derivative_free_random_search_16",
            candidate_ref=tool_rec.tool_digest,
            candidate_is_tool_digest=True,
            declared_scope={
                "domain": SpongeLatticeNM2021Pack.PACK_ID,
                "min_width_range": [0.04, 0.25],
                "max_width_range": [0.04, 0.25],
            },
            task_ids=["nm2021_design_a_track_s"],
            min_oracle_cost_reduction=0.50,
            require_non_degraded_quality=True,
            rationale="Replace 16-call derivative-free search with Tier-1 qualified adjoint multi-mode optimizer.",
        )

        # Post-freeze paired trial: run adjoint multi-mode optimization using forged tool
        t_opt0 = time.perf_counter()
        opt_raw, opt_history = optimize_track_s_multimode(
            design_a,
            max_volume=vol_a,
            min_width=0.05,
            max_width=0.24,
            n_steps=20,
            beta_ks=12.0,
            stiffness_weight=0.35,
        )
        opt_compute_sec = time.perf_counter() - t_opt0

        cand_opt, _ = harness.candidate_canonicalize(
            raw_candidate=opt_raw, spec_digest=sealed_spec.spec_digest
        )
        assert len(cand_opt.feasibility_faults) == 0, f"Infeasible Track S opt: {cand_opt.feasibility_faults}"

        # Independent Validation on Frozen Reference Oracle WITH Tier-2 Robustness (Zero Waiver!)
        ev_opt, _ = harness.oracle_evaluate(
            candidate=cand_opt,
            spec_digest=sealed_spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
        )

        paired = PairedOutcome(
            trial_id="paired-nm2021-01",
            task_id="nm2021_design_a_track_s",
            base_record_id=base_ev["record_id"],
            candidate_record_id=ev_opt["record_id"],
            base_cost=CostVector(oracle_calls=base_calls, compute_sec=base_sec),
            candidate_cost=CostVector(
                oracle_calls=int(ev_opt["cost"]["oracle_calls"]),
                compute_sec=opt_compute_sec + float(ev_opt["cost"]["compute_sec"]),
            ),
            base_primary=base_ev["metrics"]["norm_critical_stress"],
            candidate_primary=ev_opt["metrics"]["norm_critical_stress"],
            higher_is_better=True,
        )
        rsi_res, _ = harness.rsi_resolve_revision(
            revision_id=prop["revision_id"],
            disposition="adopt",
            paired_outcomes=[paired],
            notes="Adjoint multi-mode optimizer achieved higher buckling stress & lower oracle calls.",
        )

        # ------------------------------------------------------------------
        # 6. Beat-the-Paper 5-Rule Verification (Track S, Zero Waiver)
        # ------------------------------------------------------------------
        anchor = PaperBaselineAnchor(
            paper_id="fernandes_nature_materials_2021_design_a",
            task_kind="paper_original",
            reported_primary=PUBLISHED_NM2021_DATA["A"]["fig2_fea_peak_norm_stress"],
            oracle_reproduced_primary=ev_design_a["metrics"]["norm_critical_stress"],
            reproduction_tol_rel=0.10,
            oracle_secondary={
                "axial_stiffness": ev_design_a["metrics"]["axial_stiffness"],
                "critical_buckling_load": ev_design_a["metrics"]["critical_buckling_load"],
            },
            oracle_worst_case_primary=ev_design_a["worst_case_metrics"]["norm_critical_stress"],
            zone_c_digest=harness.zone_c_digest,
        )
        btp_res, _ = harness.scientist_checkpoint(
            mode="check_beat_the_paper",
            candidate_record_id=ev_opt["record_id"],
            anchor=anchor,
            track="Track_S",
            higher_is_better=True,
            secondary_directions={
                "axial_stiffness": "higher",
                "critical_buckling_load": "higher",
            },
        )

        budget, _ = harness.budget_status()

        summary: dict[str, Any] = {
            "paper": "Fernandes, Aizenberg, Weaver & Bertoldi, Nature Materials 2021 (DOI 10.1038/s41563-020-0798-1)",
            "zone_c_digest": harness.zone_c_digest,
            "reproduction_table": repro_table,
            "design_a_ratios": {
                "oracle_A_over_B_stress": repro_table["A"]["oracle_norm_critical_stress"]
                / repro_table["B"]["oracle_norm_critical_stress"],
                "oracle_A_over_C_stress": repro_table["A"]["oracle_norm_critical_stress"]
                / repro_table["C"]["oracle_norm_critical_stress"],
                "oracle_A_over_D_stress": repro_table["A"]["oracle_norm_critical_stress"]
                / repro_table["D"]["oracle_norm_critical_stress"],
                "published_fig2_A_over_B": PUBLISHED_NM2021_DATA["A"]["fig2_fea_peak_norm_stress"]
                / PUBLISHED_NM2021_DATA["B"]["fig2_fea_peak_norm_stress"],
                "published_fig2_A_over_C": PUBLISHED_NM2021_DATA["A"]["fig2_fea_peak_norm_stress"]
                / PUBLISHED_NM2021_DATA["C"]["fig2_fea_peak_norm_stress"],
                "published_fig2_A_over_D": PUBLISHED_NM2021_DATA["A"]["fig2_fea_peak_norm_stress"]
                / PUBLISHED_NM2021_DATA["D"]["fig2_fea_peak_norm_stress"],
            },
            "qualification": {
                "tool_digest": tool_rec.tool_digest,
                "status": cert.status.value,
                "n_calibration_points": cert.n_calibration_points,
                "max_error": cert.max_error,
                "q95_error": cert.q95_error,
                "signed_bias": cert.signed_bias,
                "speedup": cert.speedup,
                "tier0_checks": cert.tier0_checks,
            },
            "rsi_resolution": rsi_res,
            "design_a_eval": {
                "metrics": ev_design_a["metrics"],
                "worst_case_metrics": ev_design_a["worst_case_metrics"],
                "admission_status": ev_design_a["admission_status"],
            },
            "track_s_opt_eval": {
                "record_id": ev_opt["record_id"],
                "metrics": ev_opt["metrics"],
                "worst_case_metrics": ev_opt["worst_case_metrics"],
                "admission_status": ev_opt["admission_status"],
                "exact_rsi_admitted": ev_opt["exact_rsi_admitted"],
                "min_width": float(min(opt_raw["widths"])),
                "max_width": float(max(opt_raw["widths"])),
                "n_opt_steps": len(opt_history),
                "opt_compute_sec": opt_compute_sec,
            },
            "beat_the_paper": btp_res,
            "budget": budget,
        }

        out_path = EXP_DIR / "experiment_summary.json"
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
    finally:
        harness.close()


if __name__ == "__main__":
    res = run_experiment()
    print("=== Iron Law 1 Reproduction Table (Designs A-D) ===")
    for k, v in res["reproduction_table"].items():
        print(
            f"  Design {k}: oracle_sig={v['oracle_norm_critical_stress']:.6f} "
            f"(Fig2={v['published_fig2_fea_peak']:.6f}, rel={v['rel_diff_vs_fig2']*100:.2f}%; "
            f"Fig3d={v['published_fig3d_linear_buckling']:.6f}, rel={v['rel_diff_vs_fig3d']*100:.2f}%), "
            f"P_cr={v['oracle_critical_buckling_load']:.5f}, K_ax={v['oracle_axial_stiffness']:.5f}, "
            f"gap={v['mode_gap_ratio']:.4f}"
        )
    print("\n=== Forged Tool Qualification ===")
    q = res["qualification"]
    print(
        f"  status={q['status']}, max_err={q['max_error']:.4f}, q95={q['q95_error']:.4f}, "
        f"speedup={q['speedup']:.2f}x, n_cal={q['n_calibration_points']}"
    )
    print("\n=== Bounded RSI Resolution ===")
    r = res["rsi_resolution"]
    print(
        f"  disposition={r['disposition']}, base_calls={r['base_oracle_calls']}, "
        f"cand_calls={r['candidate_oracle_calls']}, upfront_qual={r['upfront_forge_and_qual_oracle_calls']}, "
        f"marginal_saved={r['marginal_oracle_saved']}, break_even_tasks={r['amortization_break_even_tasks']}"
    )
    print("\n=== Track S Beat-the-Paper Comparison ===")
    da = res["design_a_eval"]
    opt = res["track_s_opt_eval"]
    print(
        f"  Design A   : norm_sig={da['metrics']['norm_critical_stress']:.6f}, "
        f"wc_sig={da['worst_case_metrics']['norm_critical_stress']:.6f}, "
        f"P_cr={da['metrics']['critical_buckling_load']:.5f}, K_ax={da['metrics']['axial_stiffness']:.5f}, "
        f"vol={da['metrics']['total_volume']:.4f}"
    )
    print(
        f"  Track S Opt: norm_sig={opt['metrics']['norm_critical_stress']:.6f} "
        f"(+{(opt['metrics']['norm_critical_stress']/da['metrics']['norm_critical_stress']-1)*100:.2f}%), "
        f"wc_sig={opt['worst_case_metrics']['norm_critical_stress']:.6f} "
        f"(+{(opt['worst_case_metrics']['norm_critical_stress']/da['worst_case_metrics']['norm_critical_stress']-1)*100:.2f}%), "
        f"P_cr={opt['metrics']['critical_buckling_load']:.5f}, "
        f"K_ax={opt['metrics']['axial_stiffness']:.5f} "
        f"(+{(opt['metrics']['axial_stiffness']/da['metrics']['axial_stiffness']-1)*100:.2f}%), "
        f"vol={opt['metrics']['total_volume']:.4f}, min_w={opt['min_width']:.5f}"
    )
    print("\n=== Beat-the-Paper 5-Rule Verdict ===")
    print(" ", res["beat_the_paper"])
