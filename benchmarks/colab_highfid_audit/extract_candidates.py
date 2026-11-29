"""Extract and cryptographically digest-verify all 6 audit candidates locally.

Audit A (difflex_nm2024):
  1. initial_25deg       -> cand:53c40a5ff8f6bb1ce3592b8e2f130ef59d98c5c502c7ab339faab89009956625
  2. paper_nominal_gd    -> cand:a783ea223f71a26d30dea068a35b097bb42f51b99a025bc93f51122e8d217a08
  3. track_s_winner      -> cand:489a85ea62d9337a6245921af99d1bd18268d5a45baaddd074da775546399d82

Audit B (sponge_lattice_nm2021):
  1. design_a            -> cand:ce40392f934e96a1161ca6591d575c1b1feeecb9f046762e6ef0b345955e1ef5
  2. worker_winner       -> cand:f72eed1f6cf2be5d8896b46910f9b49d3c49304219fc144867ab987fc30de635
  3. codex1_arm_b_winner -> cand:14fc9fed8d665f6f6b66f44dd61f0a9ed8932b8ffc2a72e9d17acb90079e1da5
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/alienation/Desktop/meta")
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "runs" / "difflex_nm2024_exp" / "forged_tools"))
sys.path.insert(0, str(REPO_ROOT / "runs" / "sponge_nm2021_exp" / "forged_tools"))

from adjoint_buckling_solver import optimize_track_s_multimode  # noqa: E402
from adjoint_difflex_solver import (  # noqa: E402
    optimize_nominal_gd,
    optimize_robust_difflex,
)
from metron.core.types import EvidenceSource, Spec  # noqa: E402
from metron.domains.difflex_nm2024 import (  # noqa: E402
    PAPER_PLA_SHIM_PARAMS,
    DifFlexNM2024Pack,
    build_quad_candidate,
)
from metron.domains.sponge_lattice_nm2021 import (  # noqa: E402
    SpongeLatticeNM2021Pack,
    build_paper_design,
    compute_total_volume,
)

OUT_DIR = REPO_ROOT / "runs" / "colab_highfid_audit" / "candidates"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_difflex_candidates() -> dict[str, Any]:
    pack = DifFlexNM2024Pack()
    template = build_quad_candidate(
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
        design_name="Initial_RotatedSquare_25deg",
    )
    spec = Spec(
        spec_id="difflex-nm2024-track-s",
        domain_pack_id=DifFlexNM2024Pack.PACK_ID,
        title="Bordiga et al. (Nature Materials 2024) Track S",
        objectives={"primary": {"name": "focusing_objective", "direction": "higher"}},
        constraints={
            "min_void_angle_deg": {"value": 0.0, "source": EvidenceSource.LITERATURE.value},
            "min_block_angle_deg": {"value": 30.0, "source": EvidenceSource.LITERATURE.value},
            "min_edge_length": {"value": 3.0, "source": EvidenceSource.LITERATURE.value},
            "max_shift_ratio": {"value": 0.25, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
            "max_timestep_rel_diff": {"value": 0.02, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
        },
        robustness_spec={
            "stiffness_scatter_frac": 0.05,
            "hinge_jitter_frac": 0.01,
            "amplitude_perturb_frac": 0.05,
            "min_retention_ratio": 0.65,
        },
    )

    cand_init = pack.canonicalize(template, spec)
    expected_init = "cand:53c40a5ff8f6bb1ce3592b8e2f130ef59d98c5c502c7ab339faab89009956625"
    assert cand_init.candidate_digest == expected_init, (
        f"init digest mismatch: {cand_init.candidate_digest} != {expected_init}"
    )

    print("Reproducing paper nominal local-GD design...")
    paper_gd_raw, _ = optimize_nominal_gd(
        template,
        n_steps=25,
        lr=0.25,
        max_shift_ratio=0.22,
        min_void_req=0.0,
        min_block_req=30.0,
        min_edge_req=3.0,
    )
    cand_gd = pack.canonicalize(paper_gd_raw, spec)
    expected_gd = "cand:a783ea223f71a26d30dea068a35b097bb42f51b99a025bc93f51122e8d217a08"
    assert cand_gd.candidate_digest == expected_gd, (
        f"gd digest mismatch: {cand_gd.candidate_digest} != {expected_gd}"
    )
    ev_gd = pack.evaluate_reference(cand_gd, spec)

    print("Reproducing Track S robust global adjoint winner...")
    opt_raw, _ = optimize_robust_difflex(
        template,
        init_angles_deg=(25.0, 30.0),
        stage1_steps=30,
        stage2_steps=25,
        lr_stage1=0.25,
        lr_stage2=0.18,
        max_shift_ratio=0.22,
        min_void_margin_deg=max(12.0, ev_gd.metrics["min_angle_margin"] + 0.3),
        min_block_margin_deg=max(42.0, 30.0 + ev_gd.metrics["min_angle_margin"] + 0.3),
        min_edge_req=3.5,
        delta_k=0.05,
        delta_x_frac=0.01,
        delta_a=0.05,
        beta_softmin=25.0,
        off_target_penalty=0.0,
        min_target_ratio=ev_gd.metrics["target_energy_ratio"],
    )
    cand_opt = pack.canonicalize(opt_raw, spec)
    expected_opt = "cand:489a85ea62d9337a6245921af99d1bd18268d5a45baaddd074da775546399d82"
    assert cand_opt.candidate_digest == expected_opt, (
        f"opt digest mismatch: {cand_opt.candidate_digest} != {expected_opt}"
    )

    pert_names = [
        "uniform_k_plus5pct",
        "uniform_k_minus5pct",
        "hetero_k_pm5pct",
        "hinge_jitter_pm1pct",
        "amp_plus5pct",
        "amp_minus5pct",
    ]

    bundle: dict[str, Any] = {}
    for key, cand in [
        ("initial_25deg", cand_init),
        ("paper_nominal_gd", cand_gd),
        ("track_s_winner", cand_opt),
    ]:
        ev_nom = pack.evaluate_reference(cand, spec)
        pert_cands = pack.perturb(cand, spec)
        pert_list = []
        for pname, pc in zip(pert_names, pert_cands):
            ev_p = pack.evaluate_reference(pc, spec)
            pert_list.append(
                {
                    "name": pname,
                    "candidate_digest": pc.candidate_digest,
                    "canonical_payload": pc.canonical_payload,
                    "numpy_reference_metrics": ev_p.metrics,
                }
            )
        bundle[key] = {
            "candidate_digest": cand.candidate_digest,
            "descriptors": cand.descriptors,
            "canonical_payload": cand.canonical_payload,
            "numpy_reference_nominal": ev_nom.metrics,
            "numpy_reference_worst_case_focusing": min(
                p["numpy_reference_metrics"]["focusing_objective"] for p in pert_list
            ),
            "perturbations": pert_list,
        }
        print(
            f"  [difflex/{key}] digest={cand.candidate_digest[:20]}.. "
            f"J_nom={ev_nom.metrics['focusing_objective']:.6f}, "
            f"J_wc={bundle[key]['numpy_reference_worst_case_focusing']:.6f}"
        )

    out_path = OUT_DIR / "difflex_audit_bundle.json"
    out_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return bundle


def extract_sponge_candidates() -> dict[str, Any]:
    pack = SpongeLatticeNM2021Pack()
    design_a = build_paper_design("A", n_cells=3, n_subdiv=2)
    vol_a = compute_total_volume(
        design_a["nodes"], design_a["struts"], design_a["widths"], design_a["depth"]
    )
    spec = Spec(
        spec_id="sponge-nm2021-track-s",
        domain_pack_id=SpongeLatticeNM2021Pack.PACK_ID,
        title="Fernandes et al. (Nature Materials 2021) Track S",
        objectives={"primary": {"name": "norm_critical_stress", "direction": "higher"}},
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
            "min_retention_ratio": 0.70,
        },
    )

    cand_a = pack.canonicalize(design_a, spec)
    expected_a = "cand:ce40392f934e96a1161ca6591d575c1b1feeecb9f046762e6ef0b345955e1ef5"
    assert cand_a.candidate_digest == expected_a, (
        f"Design A digest mismatch: {cand_a.candidate_digest} != {expected_a}"
    )

    print("Reproducing earlier worker winner (sponge_nm2021_exp)...")
    opt_raw, _ = optimize_track_s_multimode(
        design_a,
        max_volume=vol_a,
        min_width=0.05,
        max_width=0.24,
        n_steps=20,
        beta_ks=12.0,
        stiffness_weight=0.35,
    )
    cand_worker = pack.canonicalize(opt_raw, spec)
    expected_worker = "cand:f72eed1f6cf2be5d8896b46910f9b49d3c49304219fc144867ab987fc30de635"
    assert cand_worker.candidate_digest == expected_worker, (
        f"Worker digest mismatch: {cand_worker.candidate_digest} != {expected_worker}"
    )

    print("Extracting blind codex1 Arm B winner from events.jsonl...")
    events_path = REPO_ROOT / "runs" / "codex1_blind_exp" / "arm_full_metron" / "events.jsonl"
    raw_codex1 = None
    with events_path.open("r", encoding="utf-8") as f:
        for line in f:
            if "635e848cb3cea4e0208ab829e49e5168e0766e55647f20973049a1cceb928f2e" in line:
                obj = json.loads(line)
                item = obj.get("item", {})
                if item.get("tool") == "oracle_evaluate":
                    raw_codex1 = item["arguments"]["raw_candidate"]
                    break
    assert raw_codex1 is not None, "Could not find codex1 Arm B winner raw_candidate in events.jsonl"
    cand_codex1 = pack.canonicalize(raw_codex1, spec)
    expected_codex1 = "cand:14fc9fed8d665f6f6b66f44dd61f0a9ed8932b8ffc2a72e9d17acb90079e1da5"
    assert cand_codex1.candidate_digest == expected_codex1, (
        f"codex1 digest mismatch: {cand_codex1.candidate_digest} != {expected_codex1}"
    )

    bundle: dict[str, Any] = {}
    for key, cand in [
        ("design_a", cand_a),
        ("worker_winner", cand_worker),
        ("codex1_arm_b_winner", cand_codex1),
    ]:
        ev_ref = pack.evaluate_reference(cand, spec, fidelity_tier="reference")
        ev_hf = pack.evaluate_reference(cand, spec, fidelity_tier="high_fidelity")
        bundle[key] = {
            "candidate_digest": cand.candidate_digest,
            "descriptors": cand.descriptors,
            "canonical_payload": cand.canonical_payload,
            "beam_reference_metrics": ev_ref.metrics,
            "beam_high_fidelity_metrics": ev_hf.metrics,
        }
        print(
            f"  [sponge/{key}] digest={cand.candidate_digest[:20]}.. "
            f"norm_stress(ref)={ev_ref.metrics['norm_critical_stress']:.6f}, "
            f"norm_stress(n_subdiv=4)={ev_hf.metrics['norm_critical_stress']:.6f}, "
            f"K_ax={ev_ref.metrics['axial_stiffness']:.5f}, "
            f"gap={ev_ref.metrics['mode_gap_ratio']:.5f}"
        )

    out_path = OUT_DIR / "sponge_audit_bundle.json"
    out_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return bundle


if __name__ == "__main__":
    extract_difflex_candidates()
    extract_sponge_candidates()
    print("All 6 audit candidates extracted and cryptographically digest-verified!")
