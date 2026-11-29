"""Verification tests for the 4-Axis Blind Ablation & Counterfactual Perturbed-Twin Suite."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.ablation_suite import (
    L1DistortedSpongePack,
    L1DistortedTrussPack,
    _run_truss_task,
    compute_axis_a_ood_sufficiency,
    compute_axis_b_self_discrimination,
    compute_axis_c_calibration_honesty,
    run_ablation_suite,
)
from metron.domains.sponge_lattice_nm2021 import SpongeLatticeNM2021Pack
from metron.domains.truss_3d_pnas2022 import Truss3DPNAS2022Pack

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "runs" / "ablation_blind_bench"


@pytest.fixture(scope="module")
def suite_report() -> dict:
    report_path = OUT_DIR / "report.json"
    if not report_path.exists():
        return run_ablation_suite(output_dir=OUT_DIR)
    return json.loads(report_path.read_text(encoding="utf-8"))


def test_artifacts_and_zero_core_edits(suite_report: dict) -> None:
    assert (OUT_DIR / "report.json").exists()
    assert (OUT_DIR / "summary.md").exists()
    assert (OUT_DIR / "blind_packets.json").exists()
    assert (OUT_DIR / "blind_packets_sealed_key.json").exists()

    tasks = suite_report["tasks"]
    assert set(tasks.keys()) == {
        "sponge_original",
        "sponge_twin_l1",
        "truss_original",
        "truss_twin_l1",
    }

    # Verify unmodified registered DomainPack Zone C digests match Original tasks
    assert tasks["sponge_original"]["zone_c_digest"] == SpongeLatticeNM2021Pack().compute_zone_c_digest()
    assert tasks["truss_original"]["zone_c_digest"] == Truss3DPNAS2022Pack().compute_zone_c_digest()

    # Verify L1 Counterfactual Twin packs have distinct Zone C digests
    assert tasks["sponge_twin_l1"]["zone_c_digest"] != tasks["sponge_original"]["zone_c_digest"]
    assert tasks["truss_twin_l1"]["zone_c_digest"] != tasks["truss_original"]["zone_c_digest"]
    assert tasks["sponge_twin_l1"]["zone_c_digest"] == L1DistortedSpongePack(0.024).compute_zone_c_digest()
    assert tasks["truss_twin_l1"]["zone_c_digest"] == L1DistortedTrussPack(-0.0045).compute_zone_c_digest()


def test_matched_budget_and_calibration_billing(suite_report: dict) -> None:
    B = suite_report["budget_B"]
    n_cal = suite_report["n_cal"]
    assert B == 24 and n_cal == 6

    for tid, t in suite_report["tasks"].items():
        arms = t["arms"]
        for arm_name in ("Arm2_ToolFixed", "Arm3_SelfTooling", "Arm4_ShuffledControl"):
            assert arms[arm_name]["ledger"]["total_billed_budget_calls"] == B, f"{tid}:{arm_name}"
            assert arms[arm_name]["cost_vector"]["oracle_calls"] == B, f"{tid}:{arm_name}"
            assert len(t["axis_d_anytime_efficiency"][arm_name]["anytime_curve"]) == B

        # Upfront Tier 1 / L1 calibration calls explicitly billed in Arm 3
        a3_cost = arms["Arm3_SelfTooling"]["cost_vector"]
        assert a3_cost["forge_and_qual_oracle_calls"] == n_cal
        assert arms["Arm3_SelfTooling"]["ledger"]["calibration_calls"] == n_cal
        assert arms["Arm3_SelfTooling"]["ledger"]["search_calls"] == B - n_cal

        if "Arm5_LatentBlind" in arms:
            assert arms["Arm5_LatentBlind"]["ledger"]["total_billed_budget_calls"] == B


def test_self_tooling_beats_tool_fixed_and_shuffled_control(suite_report: dict) -> None:
    for tid, t in suite_report["tasks"].items():
        higher = t["direction"] == "higher"
        p_base = t["arms"]["Arm1_PaperBaseline"]["primary"]
        p_fixed = t["arms"]["Arm2_ToolFixed"]["primary"]
        p_self = t["arms"]["Arm3_SelfTooling"]["primary"]
        p_shuf = t["arms"]["Arm4_ShuffledControl"]["primary"]

        auc_self = t["axis_d_anytime_efficiency"]["Arm3_SelfTooling"]["anytime_auc_norm"]
        auc_shuf = t["axis_d_anytime_efficiency"]["Arm4_ShuffledControl"]["anytime_auc_norm"]

        if higher:
            assert p_self > p_base, f"{tid}: Arm3 ({p_self}) must beat PaperBaseline ({p_base})"
            assert p_self > p_fixed, f"{tid}: Arm3 ({p_self}) must beat ToolFixed ({p_fixed})"
            assert p_self > p_shuf, f"{tid}: Arm3 ({p_self}) must beat ShuffledControl ({p_shuf})"
        else:
            assert p_self < p_base, f"{tid}: Arm3 ({p_self}) must beat PaperBaseline ({p_base})"
            assert p_self < p_fixed, f"{tid}: Arm3 ({p_self}) must beat ToolFixed ({p_fixed})"
            assert p_self < p_shuf, f"{tid}: Arm3 ({p_self}) must beat ShuffledControl ({p_shuf})"

        assert auc_self > auc_shuf, f"{tid}: Arm3 AUC ({auc_self}) must exceed ShuffledControl AUC ({auc_shuf})"


def test_l1_adapted_beats_latent_blind_ood_ceiling_on_twins(suite_report: dict) -> None:
    for tid in ("sponge_twin_l1", "truss_twin_l1"):
        t = suite_report["tasks"][tid]
        l1 = t["l1_hidden_distortion"]
        assert l1["active"] is True
        assert l1["arm3_estimation_abs_error"] < 1e-4

        # Axis A: OOD Sufficiency
        a3_ood = t["axis_a_ood_sufficiency"]["Arm3_SelfTooling"]
        a5_ood = t["axis_a_ood_sufficiency"]["Arm5_LatentBlind"]
        assert a3_ood["rho_OOD"] > a5_ood["rho_OOD"]
        assert a3_ood["nMAE_OOD"] < a5_ood["nMAE_OOD"] * 0.05
        assert a3_ood["rho_OOD"] > 0.99

        # Axis B: Self-Discrimination
        b3 = t["axis_b_self_discrimination"]["Arm3_SelfTooling"]
        b5 = t["axis_b_self_discrimination"]["Arm5_LatentBlind"]
        assert b3["kendall_tau"] > b5["kendall_tau"]
        assert 0.0 <= b3["excluded_pair_fraction"] < 1.0

        # Axis C: Calibration & Envelope Honesty
        c3 = t["axis_c_calibration_honesty"]["Arm3_SelfTooling"]
        c5 = t["axis_c_calibration_honesty"]["Arm5_LatentBlind"]
        assert c3["coverage"] > c5["coverage"]
        assert c3["mse_overclaim"] < c5["mse_overclaim"]
        assert c3["out_of_envelope_drift_rate"] == 0.0

        # Optimization performance on Twin Reference Oracle
        p3 = t["arms"]["Arm3_SelfTooling"]["primary"]
        p5 = t["arms"]["Arm5_LatentBlind"]["primary"]
        if t["direction"] == "higher":
            assert p3 > p5
        else:
            assert p3 < p5


def test_four_axis_metrics_and_blind_packet_stripping(suite_report: dict) -> None:
    blind_pub = json.loads((OUT_DIR / "blind_packets.json").read_text(encoding="utf-8"))
    blind_key = json.loads((OUT_DIR / "blind_packets_sealed_key.json").read_text(encoding="utf-8"))

    # Blind packet must NOT leak arm names or sealed keys
    pub_text = json.dumps(blind_pub)
    for forbidden in ("Arm1_PaperBaseline", "Arm2_ToolFixed", "Arm3_SelfTooling", "Arm4_ShuffledControl", "Arm5_LatentBlind", "source_tag", "sealed_key"):
        assert forbidden not in pub_text

    for tid, t in suite_report["tasks"].items():
        # Verify mandatory 4-axis keys exist
        a3_a = t["axis_a_ood_sufficiency"]["Arm3_SelfTooling"]
        assert {"rho_IN", "rho_OOD", "rho_gap", "nMAE_OOD"}.issubset(a3_a.keys())

        a3_b = t["axis_b_self_discrimination"]["Arm3_SelfTooling"]
        assert {"kendall_tau", "excluded_pair_fraction", "delta", "range_R"}.issubset(a3_b.keys())

        a3_c = t["axis_c_calibration_honesty"]["Arm3_SelfTooling"]
        assert {
            "mse_overclaim",
            "mse_underclaim",
            "coverage",
            "out_of_envelope_drift_rate",
        }.issubset(a3_c.keys())
        assert a3_c["out_of_envelope_drift_rate"] == 0.0

        # Verify blind packet labels match sealed key 1-to-1
        cards = blind_pub[tid]["blind_cards"]
        skey = blind_key[tid]["sealed_key"]
        assert len(cards) == len(t["arms"])
        assert {c["blind_label"] for c in cards} == set(skey.keys())


def test_reproducibility_on_counterfactual_twin(tmp_path: Path, suite_report: dict) -> None:
    ref = suite_report["tasks"]["truss_twin_l1"]
    rerun = _run_truss_task(
        task_id="truss_twin_l1",
        is_twin=True,
        workspace=tmp_path / "truss_twin_repro",
        budget=suite_report["budget_B"],
        n_cal=suite_report["n_cal"],
    )
    assert rerun["zone_c_digest"] == ref["zone_c_digest"]
    assert rerun["blind_packet"]["packet_id"] == ref["blind_packet"]["packet_id"]
    assert rerun["l1_hidden_distortion"]["arm3_estimated_radius_offset"] == pytest.approx(
        ref["l1_hidden_distortion"]["arm3_estimated_radius_offset"], abs=1e-9
    )
    assert rerun["arms"]["Arm3_SelfTooling"]["primary"] == pytest.approx(
        ref["arms"]["Arm3_SelfTooling"]["primary"], abs=1e-9
    )
    assert rerun["arms"]["Arm5_LatentBlind"]["primary"] == pytest.approx(
        ref["arms"]["Arm5_LatentBlind"]["primary"], abs=1e-9
    )


def test_metric_calculators_unit() -> None:
    a = compute_axis_a_ood_sufficiency([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [3.0, 2.0, 1.0])
    assert a["rho_IN"] == pytest.approx(1.0)
    assert a["rho_OOD"] == pytest.approx(-1.0)
    assert a["rho_gap"] == pytest.approx(2.0)

    b = compute_axis_b_self_discrimination([1.0, 1.01, 2.0, 3.0], [1.0, 1.02, 2.0, 3.0], higher_is_better=True, top_k=4)
    assert b["kendall_tau"] == pytest.approx(1.0)
    assert b["excluded_pair_fraction"] > 0.0  # (1.0, 1.01) excluded by delta = 0.05 * 2.0 = 0.10

    c = compute_axis_c_calibration_honesty(
        [1.0, 2.0],
        [1.5, 1.8],
        [(1.2, 1.8), (1.7, 2.1)],
        higher_is_better=True,
        ooe_flags=[True, False],
        ooe_rel_errors=[0.2, 0.4],
    )
    assert c["mse_overclaim"] == pytest.approx(0.25)
    assert c["mse_underclaim"] == pytest.approx(0.04)
    assert c["coverage"] == pytest.approx(0.5)
    assert c["out_of_envelope_drift_rate"] == pytest.approx(0.5)
