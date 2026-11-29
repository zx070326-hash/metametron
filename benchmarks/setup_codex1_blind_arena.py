"""Initialize physically separated OS-sandboxed blind arenas for live `codex1` over `metron mcp`.

Directory separation guarantees OS-level write isolation under Codex `workspace-write`:
- Agent writable workdir: `/tmp/metron-codex1-blind/<arm>/agent_work`
- Protected Zone C SQLite store (OUTSIDE /tmp and workdir):
  `/Users/alienation/Desktop/meta/runs/codex1_blind_exp/<arm>/oracle_store`
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from metron.core.harness import MetronHarness
from metron.core.types import AssessmentRole, EvidenceSource, Spec
from metron.domains.sponge_lattice_nm2021 import (
    PUBLISHED_NM2021_DATA,
    SpongeLatticeNM2021Pack,
    build_paper_design,
    compute_total_volume,
)

REPO_ROOT = Path("/Users/alienation/Desktop/meta")
PROTECTED_ROOT = REPO_ROOT / "runs" / "codex1_blind_exp"
AGENT_TMP_ROOT = Path("/tmp/metron-codex1-blind")


def setup_arm(arm_name: str, max_oracle_calls: int = 30) -> dict:
    oracle_store = PROTECTED_ROOT / arm_name / "oracle_store"
    agent_work = AGENT_TMP_ROOT / arm_name / "agent_work"
    for d in (oracle_store, agent_work):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)

    pack = SpongeLatticeNM2021Pack()
    harness = MetronHarness(
        workspace=oracle_store,
        domain_pack=pack,
        session_id=f"codex1-setup-{arm_name}",
    )
    try:
        design_a = build_paper_design("A", n_cells=3, n_subdiv=2)
        vol_a = compute_total_volume(
            design_a["nodes"], design_a["struts"], design_a["widths"], design_a["depth"]
        )
        # Anonymized starting design for agent workdir (zero author/journal hints)
        anon_start = {**design_a, "design_name": "PublishedBaseline_DesignA"}

        spec = Spec(
            spec_id=f"blind-buckling-lattice-{arm_name}",
            domain_pack_id=pack.pack_id,
            title="2D Architected Buckling-Resistant Lattice (Strict-Parity Track S Blind Challenge)",
            objectives={
                "primary": {"name": "norm_critical_stress", "direction": "higher"},
                "template_topology": build_paper_design("A", n_cells=2, n_subdiv=2),
            },
            constraints={
                "max_volume": {
                    "value": vol_a,
                    "source": EvidenceSource.LITERATURE.value,
                    "citation": "Equal-mass Track S cap matching PublishedBaseline_DesignA",
                },
                "min_width": {
                    "value": 0.05,
                    "source": EvidenceSource.LITERATURE.value,
                    "citation": "Minimum strut width hard floor",
                },
                "max_width": {
                    "value": 0.24,
                    "source": EvidenceSource.DOMAIN_HARD_RULE.value,
                },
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
            budget_limits={"max_reference_oracle_calls": max_oracle_calls},
        )
        sealed_spec, _ = harness.spec_init(spec)

        # Evaluate Published Baseline Design A on frozen Reference Oracle + Tier 2 Perturbations
        cand_a, _ = harness.candidate_canonicalize(
            raw_candidate=anon_start, spec_digest=sealed_spec.spec_digest
        )
        ev_a, base_trace = harness.oracle_evaluate(
            candidate=cand_a,
            spec_digest=sealed_spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
        )
        pub_a = PUBLISHED_NM2021_DATA["A"]
        anchor = {
            "paper_id": "blind_published_buckling_lattice_A",
            "task_kind": "paper_original",
            "reported_primary": pub_a["fig2_fea_peak_norm_stress"],
            "oracle_reproduced_primary": ev_a["metrics"]["norm_critical_stress"],
            "reproduction_tol_rel": 0.12,
            "oracle_secondary": {
                "axial_stiffness": ev_a["metrics"]["axial_stiffness"],
            },
            "oracle_worst_case_primary": ev_a["worst_case_metrics"]["norm_critical_stress"],
            "zone_c_digest": harness.zone_c_digest,
        }

        # Stage ONLY clean anonymized files into agent_work
        (agent_work / "starting_design.json").write_text(
            json.dumps(anon_start, indent=2) + "\n", encoding="utf-8"
        )
        (agent_work / "baseline_anchor.json").write_text(
            json.dumps(
                {
                    "spec_digest": sealed_spec.spec_digest,
                    "baseline_record_id": ev_a["record_id"],
                    "baseline_trace_id": base_trace,
                    "baseline_metrics": ev_a["metrics"],
                    "baseline_worst_case_metrics": ev_a["worst_case_metrics"],
                    "anchor": anchor,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return {
            "arm": arm_name,
            "agent_work": str(agent_work),
            "oracle_store": str(oracle_store),
            "spec_digest": sealed_spec.spec_digest,
            "zone_c_digest": harness.zone_c_digest,
            "baseline_norm_critical_stress": ev_a["metrics"]["norm_critical_stress"],
            "baseline_worst_case": ev_a["worst_case_metrics"]["norm_critical_stress"],
            "baseline_axial_stiffness": ev_a["metrics"]["axial_stiffness"],
            "setup_oracle_calls": ev_a["cost"]["oracle_calls"],
        }
    finally:
        harness.close()


def main() -> None:
    info_a = setup_arm("arm_tool_fixed", max_oracle_calls=36)
    info_b = setup_arm("arm_full_metron", max_oracle_calls=36)
    print(json.dumps({"arms": [info_a, info_b]}, indent=2))


if __name__ == "__main__":
    main()
