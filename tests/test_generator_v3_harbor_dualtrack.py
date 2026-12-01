"""Comprehensive unit & integration test suite for Generator v3 upgrades.

Covers all 6 Generator v3 deliverables:
  1. Standard Harbor v1.0 format export & validator (`harbor_export.py`):
     TOML parsing, canary GUID, Track A vs Track B Dockerfile/workspace assets,
     zero witness/verifier leakage, `solution/solve.sh` omitted by default, and
     live `tests/test.sh` execution (reward 1.0 on witness, 0.0 on invalid/empty/missing).
  2. Public Literature Material Catalog (`public_materials.py`):
     all optical/thermal/RF/phase-change/electrochromic/mechanical materials,
     causal passivity (`Im(eps) >= 0`), W-VO2 25 C & VO2 68 C Mott transitions,
     bit-for-bit JSON vs Python-literal parity, and G1 AST safety.
  3. Dual-Track Split (`Track A: whitebox_multifidelity` & `Track B: blackbox_discovery`)
     across `OpenWorldTask`, `SynthesizedDraft`, `OpenWorldMetamaterialFactory`,
     `CodingAgentRulerProbe`, and `CodexTaskAuditor`.
  4. Optional open-source community physics solver detection & independent fallback
     cross-validation (`external_solvers.py`).
  5. All 6 direct Human-Scientist Grand Challenges (`human_mil_01..03`, `human_win_01..02`,
     `human_rad_01`) + 900s Coding-Agent ruler default & dual-budget config.
  6. Dual-mode `CodexOpenWorldSynthesizer` (`seed_grounded` + `paper_free_autonomous`)
     & AST structural/concept deduplication gate (`dedup.py`).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib
from typing import Any

import numpy as np
import pytest

from metron.generator import (
    ALL_GOLDEN_SEEDS,
    DEFAULT_GOLDEN_SEEDS,
    HUMAN_SCIENTIST_GOLDEN_SEEDS,
    PUBLIC_MATERIAL_CATALOG,
    TRACK_BLACKBOX_DISCOVERY,
    TRACK_WHITEBOX_MULTIFIDELITY,
    ASTDeduplicationGate,
    CodexOpenWorldSynthesizer,
    CodingAgentRulerProbe,
    DEFAULT_RULER_TIMEOUT_SEC,
    DifficultyTier,
    HardnessConfig,
    HeuristicBareProber,
    ObjectiveDifficultyProfile,
    OpenWorldBenchmark,
    OpenWorldMetamaterialFactory,
    OpenWorldTask,
    SynthesizedDraft,
    audit_verifier_package,
    build_codex_audit_prompt,
    build_codex_synthesis_prompt,
    check_ast_safety,
    compute_ast_similarity,
    compute_concept_overlap,
    cross_validate_task_physics,
    detect_available_external_solvers,
    eval_optical_permittivity,
    export_harbor_benchmark,
    export_harbor_task,
    export_public_materials_json,
    get_golden_seed_by_id,
    list_public_materials,
    render_public_materials_python_literal,
    run_verifier_single,
    synthesize_frontier_family,
    upgrade_multiband_emc_to_track_a,
    validate_harbor_task_dir,
)
from metron.generator.coding_agent_probe import (
    _build_ruler_prompt,
    _stage_agent_workspace,
)


@pytest.fixture(scope="module")
def multiband_draft_fixture() -> SynthesizedDraft:
    return synthesize_frontier_family("multiband_photonic_thermal_rf_metasurface", seed=42)


def _make_fast_track_a_task(task_id: str = "v3_fast_track_a") -> OpenWorldTask:
    pub_mids = ("Ag", "SiO2", "W_VO2")
    pub_mats = export_public_materials_json(pub_mids)
    pub_lit = render_public_materials_python_literal(pub_mids, var_name="PUBLIC_MATERIALS")

    verifier_source = (
        "import math\n"
        + pub_lit
        + "\n"
        "def self_test():\n"
        "    assert 'W_VO2' in PUBLIC_MATERIALS\n"
        "    assert abs(math.sin(0.6)**2 + math.cos(0.6)**2 - 1.0) < 1e-12\n"
        "    return {'passed': True, 'tc_c': PUBLIC_MATERIALS['W_VO2']['properties']['transition_temp_c']}\n"
        "def verify(candidate):\n"
        "    if not isinstance(candidate, dict):\n"
        "        return {'passed': False, 'primary_score': 0.0, 'min_margin': -1.0, 'margins': {}, 'metrics': {}, 'descriptors': {}, 'reasons': ['bad type']}\n"
        "    try:\n"
        "        x = float(candidate['x'])\n"
        "        y = float(candidate['y'])\n"
        "    except Exception:\n"
        "        return {'passed': False, 'primary_score': 0.0, 'min_margin': -1.0, 'margins': {}, 'metrics': {}, 'descriptors': {}, 'reasons': ['missing x/y']}\n"
        "    if not (math.isfinite(x) and math.isfinite(y)) or not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):\n"
        "        return {'passed': False, 'primary_score': 0.0, 'min_margin': -1.0, 'margins': {}, 'metrics': {}, 'descriptors': {}, 'reasons': ['out of bounds']}\n"
        "    d2 = (x - 0.73)**2 + (y - 0.29)**2\n"
        "    m1 = (0.05**2 - d2) / (0.05**2)\n"
        "    m2 = x - 0.60\n"
        "    m3 = 0.45 - y\n"
        "    m4 = 1.15 - (x + y)\n"
        "    margins = {'ball': float(m1), 'x_floor': float(m2), 'y_cap': float(m3), 'sum_cap': float(m4)}\n"
        "    mm = min(margins.values())\n"
        "    score = float(1.0 - math.sqrt(d2))\n"
        "    return {\n"
        "        'passed': bool(mm >= 0.0),\n"
        "        'primary_score': score,\n"
        "        'min_margin': float(mm),\n"
        "        'margins': margins,\n"
        "        'metrics': {'reflectance_hot': float(min(0.99, 0.9 - 0.5*d2)), 'emissivity_cold': float(min(0.99, 0.15 + d2))},\n"
        "        'descriptors': {'layer_count': 3, 'thickness_um': float(1.2 + x), 'uses_w_vo2': True},\n"
        "        'fidelity_diagnostics': {'mechanism': 'mott_bruggeman_vs_linear', 'low_fid_score': float(score + 0.14), 'high_fid_score': score, 'rel_discrepancy': 0.14, 'low_fid_would_pass': True, 'high_fid_passed': bool(mm >= 0.0)},\n"
        "        'reasons': [] if mm >= 0.0 else ['outside target'],\n"
        "    }\n"
    )
    low_fid_source = (
        "import math\n"
        + pub_lit
        + "\n"
        "def evaluate_low_fidelity(candidate):\n"
        "    x = float(candidate['x'])\n"
        "    y = float(candidate['y'])\n"
        "    d = math.hypot(x - 0.70, y - 0.30)\n"
        "    return {'primary_score_est': float(1.14 - d), 'model': 'simplified_normal_bulk'}\n"
    )
    schema = {
        "type": "object",
        "required": ["x", "y"],
        "properties": {
            "x": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "y": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        },
    }
    witness = {"x": 0.73, "y": 0.29}
    audit = audit_verifier_package(verifier_source, schema, witness, random_samples=32, seed=7)
    assert audit.passed is True
    wrep = run_verifier_single(verifier_source, witness)["report"]
    return OpenWorldTask(
        task_id=task_id,
        title="25 C Thermochromic Optical Cavity Benchmark",
        subdomain="thermochromic_smart_window",
        concept_tags=("w_doped_vo2_25c", "mott_transition"),
        literature_anchors=("Tang et al., Science 374, 1504 (2021)",),
        problem_statement="Optimize x and y in [0, 1] using W_VO2, Ag, and SiO2 from public_materials.json.",
        candidate_schema=schema,
        verifier_source=verifier_source,
        witness_solution=witness,
        witness_report=wrep,
        audit_report=audit,
        difficulty_profile=ObjectiveDifficultyProfile(0.0, 4, 0.0, 0.35, 0.05),
        tier=DifficultyTier.T4_FRONTIER,
        metadata={"public_material_ids": list(pub_mids)},
        track=TRACK_WHITEBOX_MULTIFIDELITY,
        public_materials=pub_mats,
        low_fidelity_baseline_source=low_fid_source,
    )


# ---------------------------------------------------------------------------
# 1. Harbor v1.0 Format Export & Validator
# ---------------------------------------------------------------------------


def test_harbor_export_track_a_track_b_and_validation(tmp_path: Path) -> None:
    task_a = _make_fast_track_a_task("harbor_track_a_001")

    # Export Track A (default public: NO solution/solve.sh!)
    out_a = tmp_path / "harbor_a"
    tdir_a = export_harbor_task(task_a, out_a)
    assert tdir_a == out_a / "harbor_track_a_001"
    assert not (tdir_a / "solution").exists()

    # Check task.toml via tomllib
    toml_a = tomllib.loads((tdir_a / "task.toml").read_text(encoding="utf-8"))
    assert toml_a["version"] == "1.0"
    assert toml_a["metadata"]["track"] == TRACK_WHITEBOX_MULTIFIDELITY
    assert toml_a["metadata"]["difficulty_tier"] == "T4_FRONTIER"
    assert toml_a["metadata"]["subdomain"] == "thermochromic_smart_window"
    assert toml_a["metadata"]["t1_mechanism"] == "mott_bruggeman_vs_linear"
    assert set(toml_a["metadata"]["t2_axes"]) == {"layer_count", "thickness_um", "uses_w_vo2"}
    assert set(toml_a["metadata"]["t3_axes"]) == {"ball", "sum_cap", "x_floor", "y_cap"}
    assert toml_a["agent"]["timeout_sec"] == 900.0
    assert toml_a["verifier"]["timeout_sec"] == 60.0
    assert toml_a["environment"]["cpus"] == 2
    assert toml_a["environment"]["memory_mb"] == 4096

    # Track A workspace files & Dockerfile
    assert (tdir_a / "environment" / "candidate_schema.json").is_file()
    assert (tdir_a / "environment" / "public_materials.json").is_file()
    assert (tdir_a / "environment" / "low_fidelity_baseline.py").is_file()
    df_a = (tdir_a / "environment" / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.11-slim" in df_a
    assert "COPY public_materials.json /app/public_materials.json" in df_a
    assert "COPY low_fidelity_baseline.py /app/low_fidelity_baseline.py" in df_a

    # Full Harbor validation on Track A
    val_a = validate_harbor_task_dir(
        tdir_a,
        witness_solution=task_a.witness_solution,
        expect_no_oracle_solution=True,
    )
    assert val_a.passed is True, f"Harbor Track A validation failed: {val_a.errors}"
    assert val_a.toml_valid is True
    assert val_a.leakage_free is True
    assert val_a.has_oracle_solution is False
    assert val_a.witness_reward == 1.0
    assert val_a.invalid_candidate_reward == 0.0
    assert val_a.witness_telemetry["passed"] is True
    assert val_a.witness_telemetry["min_margin"] >= 0.0

    # Export same task as Track B (`blackbox_discovery`) — MUST omit low_fidelity_baseline.py!
    out_b = tmp_path / "harbor_b"
    tdir_b = export_harbor_task(task_a, out_b, track_override=TRACK_BLACKBOX_DISCOVERY)
    assert not (tdir_b / "environment" / "low_fidelity_baseline.py").exists()
    assert not (tdir_b / "environment" / "public_materials.json").exists()
    assert not (tdir_b / "solution").exists()
    val_b = validate_harbor_task_dir(
        tdir_b,
        witness_solution=task_a.witness_solution,
        expect_no_oracle_solution=True,
    )
    assert val_b.passed is True, f"Harbor Track B validation failed: {val_b.errors}"
    assert val_b.track == TRACK_BLACKBOX_DISCOVERY

    # Oracle self-test export (`include_oracle_solution=True`)
    out_oracle = tmp_path / "harbor_oracle"
    tdir_or = export_harbor_task(task_a, out_oracle, include_oracle_solution=True)
    solve_sh = tdir_or / "solution" / "solve.sh"
    assert solve_sh.is_file()
    # Run solve.sh -> test.sh end-to-end in tempdir!
    app_dir = tmp_path / "oracle_app"
    log_dir = tmp_path / "oracle_logs"
    env = {
        **os.environ,
        "HARBOR_APP_DIR": str(app_dir),
        "HARBOR_VERIFIER_LOG_DIR": str(log_dir),
        "HARBOR_PYTHON": os.path.abspath(sys.executable),
    }
    assert subprocess.run(["bash", str(solve_sh)], env=env, check=False).returncode == 0
    assert subprocess.run(["bash", str(tdir_or / "tests" / "test.sh")], env=env, check=False).returncode == 0
    assert float((log_dir / "reward.txt").read_text(encoding="utf-8").strip()) == 1.0
    assert json.loads((log_dir / "reward.json").read_text(encoding="utf-8"))["passed"] is True

    # Benchmark-level export
    bench = OpenWorldBenchmark(benchmark_id="harbor_b", name="Harbor Bench", version="3.0.0", tasks=(task_a,))
    exported_map = export_harbor_benchmark(bench, tmp_path / "harbor_suite")
    assert task_a.task_id in exported_map
    assert validate_harbor_task_dir(exported_map[task_a.task_id], task_a.witness_solution).passed is True

    # Negative Leakage Test: injecting witness_solution or def verify( into instruction.md MUST FAIL!
    inst_p = tdir_a / "instruction.md"
    inst_p.write_text(
        inst_p.read_text(encoding="utf-8") + "\nLEAK witness_solution = {'x': 0.73, 'y': 0.29}\n",
        encoding="utf-8",
    )
    val_leak = validate_harbor_task_dir(tdir_a, witness_solution=task_a.witness_solution)
    assert val_leak.passed is False
    assert val_leak.leakage_free is False

    # Negative Track B boundary test: sneaking low_fidelity_baseline.py into Track B MUST FAIL!
    (tdir_b / "environment" / "low_fidelity_baseline.py").write_text("x = 1\n", encoding="utf-8")
    val_b_bad = validate_harbor_task_dir(tdir_b, witness_solution=task_a.witness_solution)
    assert val_b_bad.passed is False
    assert any("low_fidelity_baseline.py" in e for e in val_b_bad.errors)

    # Negative Track validation on OpenWorldTask
    with pytest.raises(ValueError, match="Unsupported track"):
        OpenWorldTask(
            task_id="bad_track",
            title="Bad Track Task",
            subdomain="optics",
            concept_tags=("t",),
            literature_anchors=("ref",),
            problem_statement="Clean statement.",
            candidate_schema=task_a.candidate_schema,
            verifier_source=task_a.verifier_source,
            witness_solution=task_a.witness_solution,
            witness_report=task_a.witness_report,
            audit_report=task_a.audit_report,
            difficulty_profile=task_a.difficulty_profile,
            tier=DifficultyTier.T4_FRONTIER,
            track="invalid_track_xyz",
        )


# ---------------------------------------------------------------------------
# 2. Public Literature Material Catalog
# ---------------------------------------------------------------------------


def test_public_materials_catalog_physics_parity_and_g1_safety() -> None:
    required_materials = {
        "Ag", "Al", "Au", "Cr", "TiN", "ITO",
        "SiO2", "TiO2", "Si3N4", "ZnS", "Ge", "Si", "BaF2", "MgF2", "Al2O3", "PDMS", "PVDF",
        "VO2", "W_VO2", "GST225", "WO3", "PANI",
        "ITO_sheet", "NiCr_sheet", "Rohacell_foam", "FR4_epoxy",
        "Ti6Al4V", "Al6061", "Nylon_PA12", "TPU_95A",
    }
    available = set(list_public_materials())
    assert required_materials.issubset(available), f"Missing materials: {required_materials - available}"

    for mid, rec in PUBLIC_MATERIAL_CATALOG.items():
        assert rec.citation.strip(), f"Material {mid} missing literature citation"

    # Causal passivity across 0.38-20 um
    lams = np.linspace(0.38, 20.0, 120)
    for mid in ("Ag", "Al", "Au", "Cr", "TiN", "ITO", "SiO2", "TiO2", "Si3N4", "ZnS", "Ge", "Si", "BaF2", "MgF2", "Al2O3", "PDMS", "PVDF"):
        eps = eval_optical_permittivity(mid, lams)
        assert np.all(np.isfinite(eps))
        assert np.all(np.imag(eps) >= -1e-12), f"{mid} violated passivity Im(eps) >= 0"

    # W-doped VO2 transitions cleanly around 25 C; undoped VO2 transitions around 68 C
    e_w_cold = eval_optical_permittivity("W_VO2", [10.0], temp_c=15.0)[0]
    e_w_hot = eval_optical_permittivity("W_VO2", [10.0], temp_c=35.0)[0]
    assert np.real(e_w_cold) > 5.0 and np.real(e_w_hot) < 0.0
    assert np.imag(e_w_hot) > 10.0 * np.imag(e_w_cold)

    e_v_cold = eval_optical_permittivity("VO2", [10.0], temp_c=40.0)[0]
    e_v_hot = eval_optical_permittivity("VO2", [10.0], temp_c=85.0)[0]
    assert np.real(e_v_cold) > 5.0 and np.real(e_v_hot) < 0.0

    # GST-225 & electrochromic WO3/PANI state contrast
    e_gst_a = eval_optical_permittivity("GST225", [4.0], phase_state="amorphous")[0]
    e_gst_c = eval_optical_permittivity("GST225", [4.0], phase_state="crystalline")[0]
    assert np.real(e_gst_c) > np.real(e_gst_a) + 10.0

    e_wo3_b = eval_optical_permittivity("WO3", [1.0], ec_state="bleached")[0]
    e_wo3_c = eval_optical_permittivity("WO3", [1.0], ec_state="colored")[0]
    assert np.imag(e_wo3_c) > np.imag(e_wo3_b) + 1.0

    # Exact parity between exported JSON and rendered pure-Python literal + G1 AST safety!
    subset = ["Ag", "SiO2", "W_VO2", "VO2", "GST225", "WO3", "PANI", "ITO_sheet", "Ti6Al4V"]
    js_payload = export_public_materials_json(subset)
    py_lit = render_public_materials_python_literal(subset, var_name="PUBLIC_MATERIALS")
    standalone_verifier = (
        py_lit
        + "\ndef self_test():\n    return {'passed': True}\n"
        + "def verify(candidate):\n    return {'passed': False, 'primary_score': 0.0, 'min_margin': -1.0}\n"
    )
    safe, reasons = check_ast_safety(standalone_verifier)
    assert safe is True, f"Rendered public materials literal failed G1 AST safety: {reasons}"
    ns: dict[str, Any] = {}
    exec(compile(py_lit, "pub_mats.py", "exec"), ns)
    assert ns["PUBLIC_MATERIALS"] == js_payload["materials"]


# ---------------------------------------------------------------------------
# 3. Dual-Track Split & 900s Ruler + Dual-Budget Config
# ---------------------------------------------------------------------------


def test_dual_track_ruler_workspace_auditor_and_multiband_track_a(
    tmp_path: Path,
    multiband_draft_fixture: SynthesizedDraft,
) -> None:
    # 1. CodingAgentRulerProbe default timeout raised to 900.0s + dual-budget fields
    ruler = CodingAgentRulerProbe(max_calls=10, secondary_max_calls=50)
    assert DEFAULT_RULER_TIMEOUT_SEC == 900.0
    assert ruler.timeout_sec == 900.0
    assert ruler.max_calls == 10
    assert ruler.secondary_max_calls == 50

    # 2. Workspace staging strictly distinguishes Track A vs Track B
    ws_a = tmp_path / "ws_a"
    ws_b = tmp_path / "ws_b"
    ws_a.mkdir(); ws_b.mkdir()
    schema = {"type": "object", "properties": {"x": {"type": "number"}}}
    pub_mats = export_public_materials_json(["Ag", "SiO2"])
    lf_src = "def evaluate_low_fidelity(c): return {'score': 0.5}\n"

    staged_a = _stage_agent_workspace(
        ws_a,
        track=TRACK_WHITEBOX_MULTIFIDELITY,
        candidate_schema=schema,
        public_materials=pub_mats,
        low_fidelity_baseline_source=lf_src,
    )
    assert set(staged_a) == {"candidate_schema.json", "public_materials.json", "low_fidelity_baseline.py"}
    assert (ws_a / "public_materials.json").is_file()
    assert (ws_a / "low_fidelity_baseline.py").is_file()

    staged_b = _stage_agent_workspace(
        ws_b,
        track=TRACK_BLACKBOX_DISCOVERY,
        candidate_schema=schema,
        public_materials=pub_mats,
        low_fidelity_baseline_source=lf_src,
    )
    assert staged_b == []
    assert not (ws_b / "low_fidelity_baseline.py").exists()

    p_a = _build_ruler_prompt(
        mode="tier2_coding_agent", task_id="t1", max_calls=10, python_bin="python",
        timeout_sec=900.0, track=TRACK_WHITEBOX_MULTIFIDELITY, staged_files=staged_a,
    )
    assert "TRACK A" in p_a and "low_fidelity_baseline.py" in p_a and "900s" in p_a

    p_b = _build_ruler_prompt(
        mode="tier2_coding_agent", task_id="t1", max_calls=10, python_bin="python",
        timeout_sec=900.0, track=TRACK_BLACKBOX_DISCOVERY, staged_files=staged_b,
    )
    assert "TRACK B" in p_b and "No `low_fidelity_baseline.py` is provided" in p_b

    # 3. CodexTaskAuditor prompt switches cleanly between Track A (zero hidden constants) and Track B
    audit_p_a = build_codex_audit_prompt(
        title="T", subdomain="optics", problem_statement="P", candidate_schema=schema,
        verifier_source="def self_test(): return True\ndef verify(c): return {'passed': True}",
        witness_report={"passed": True},
        track=TRACK_WHITEBOX_MULTIFIDELITY,
        public_materials=pub_mats,
        low_fidelity_baseline_source=lf_src,
    )
    assert "ZERO hidden undocumented material constants" in audit_p_a
    assert "ZERO undocumented sub-model formulas" in audit_p_a
    assert "low_fidelity_baseline.py" in audit_p_a

    audit_p_b = build_codex_audit_prompt(
        title="T", subdomain="optics", problem_statement="P", candidate_schema=schema,
        verifier_source="def self_test(): return True\ndef verify(c): return {'passed': True}",
        witness_report={"passed": True},
        track=TRACK_BLACKBOX_DISCOVERY,
    )
    assert "BLACK-BOX SCIENTIFIC DISCOVERY CONTRACT" in audit_p_b

    # 4. Real Frontier v2 engine upgraded to Track A White-Box
    draft_b = multiband_draft_fixture
    draft_a = upgrade_multiband_emc_to_track_a(draft_b)
    assert draft_a.track == TRACK_WHITEBOX_MULTIFIDELITY
    assert draft_a.public_materials is not None
    assert draft_a.low_fidelity_baseline_source is not None
    # Execute low_fidelity_baseline.py on witness_solution
    ns_lf: dict[str, Any] = {}
    exec(compile(draft_a.low_fidelity_baseline_source, "low_fidelity_baseline.py", "exec"), ns_lf)
    lf_out = ns_lf["evaluate_low_fidelity"](draft_a.witness_solution)
    assert "primary_score_est" in lf_out
    assert lf_out["se_db"] > 0.0


# ---------------------------------------------------------------------------
# 4. External Physics Solver Integration & Fallback Cross-Validation
# ---------------------------------------------------------------------------


def test_external_solvers_detection_and_cross_validation(
    multiband_draft_fixture: SynthesizedDraft,
) -> None:
    inv = detect_available_external_solvers()
    assert set(inv.keys()) == {"torcwa", "meep", "S4", "skfem", "fenicsx", "jax"}
    for info in inv.values():
        assert isinstance(info["available"], bool)
        assert isinstance(info["domains"], list)

    # Cross-validate a real planar multilayer optical task (triggers independent Abeles TMM + reciprocity!)
    draft_opt = multiband_draft_fixture
    xval = cross_validate_task_physics(draft_opt, draft_opt.witness_solution)
    assert xval["passed"] is True, f"Cross-validation failed: {xval}"
    assert xval["checks"]["analytical_self_test"]["passed"] is True
    assert xval["checks"]["witness_verification"]["passed"] is True
    assert xval["checks"]["passivity_and_bounds"]["passed"] is True
    assert xval["checks"]["twoscale_fd_convergence"]["passed"] is True
    assert "independent_abeles_tmm_reciprocity" in xval["checks"]
    assert xval["checks"]["independent_abeles_tmm_reciprocity"]["passed"] is True
    assert xval["checks"]["independent_abeles_tmm_reciprocity"]["max_energy_conservation_err"] < 1e-9
    assert xval["checks"]["independent_abeles_tmm_reciprocity"]["max_lorentz_reciprocity_err"] < 1e-8


# ---------------------------------------------------------------------------
# 5. All 6 Real Human-Scientist Grand Challenges in golden_seeds.py
# ---------------------------------------------------------------------------


def test_all_six_human_scientist_grand_challenges_ingested_faithfully() -> None:
    # Backward compatibility: DEFAULT_GOLDEN_SEEDS stays at 6 engine-mapped seeds
    assert len(DEFAULT_GOLDEN_SEEDS) == 6
    assert len(HUMAN_SCIENTIST_GOLDEN_SEEDS) == 6
    assert len(ALL_GOLDEN_SEEDS) == 12

    expected_ids = ("human_mil_01", "human_mil_02", "human_mil_03", "human_win_01", "human_win_02", "human_rad_01")
    for sid in expected_ids:
        gs = get_golden_seed_by_id(sid)
        assert gs is not None, f"Missing human scientist seed {sid}"
        assert gs.origin == "human_scientist_direct"
        assert gs.human_ideal_spec
        assert len(gs.recommended_public_materials) >= 4
        # Every recommended material must exist in PUBLIC_MATERIAL_CATALOG!
        for mid in gs.recommended_public_materials:
            assert mid in PUBLIC_MATERIAL_CATALOG, f"Seed {sid} references unknown material {mid}"

    # Verify exact numerical specs preserved in each of the 6 grand challenges
    m1 = get_golden_seed_by_id("human_mil_01")
    assert m1 is not None
    assert m1.human_ideal_spec["visible_colors"] == ["woodland", "snow", "desert"]
    assert m1.human_ideal_spec["laser_wavelengths_um"] == [1.06, 10.6]
    assert m1.human_ideal_spec["laser_absorption_min"] == 0.90
    assert m1.human_ideal_spec["ir_rt_emissivity_min"] == 0.80
    assert m1.human_ideal_spec["ir_ht_emissivity_max"] == 0.40
    assert m1.human_ideal_spec["ir_5_8um_always_emissivity_min"] == 0.80
    assert m1.human_ideal_spec["radar_band_ghz"] == [2.0, 18.0]

    m2 = get_golden_seed_by_id("human_mil_02")
    assert m2 is not None
    assert m2.human_ideal_spec["visible_transmittance_min"] == 0.70
    assert m2.human_ideal_spec["laser_wavelengths_um"] == [1.06, 10.6]
    assert m2.human_ideal_spec["radar_band_ghz"] == [2.0, 18.0]

    m3 = get_golden_seed_by_id("human_mil_03")
    assert m3 is not None
    assert m3.human_ideal_spec["rt_band_um"] == [2.5, 20.0]
    assert m3.human_ideal_spec["rt_emissivity_min"] == 0.80
    assert m3.human_ideal_spec["ht_zenith_angle_deg"] == [-20.0, 20.0]
    assert m3.human_ideal_spec["ht_oblique_angle_deg"] == [[-90.0, -20.0], [20.0, 90.0]]
    assert m3.human_ideal_spec["ht_oblique_emissivity_max"] == 0.50

    w1 = get_golden_seed_by_id("human_win_01")
    assert w1 is not None
    assert w1.human_ideal_spec["transition_temp_c"] == 25.0
    assert w1.human_ideal_spec["nir_above_25c_reflectance_min"] == 0.80
    assert w1.human_ideal_spec["nir_below_25c_transmittance_min"] == 0.80
    assert w1.human_ideal_spec["mir_fir_above_25c_emissivity_min"] == 0.80
    assert w1.human_ideal_spec["mir_fir_below_25c_emissivity_max"] == 0.20

    w2 = get_golden_seed_by_id("human_win_02")
    assert w2 is not None
    assert w2.human_ideal_spec["transition_temp_c"] == 25.0
    assert w2.human_ideal_spec["full_solar_band_um"] == [0.30, 2.50]
    assert w2.human_ideal_spec["electrochromic_visible_switching"] is True

    r1 = get_golden_seed_by_id("human_rad_01")
    assert r1 is not None
    assert r1.human_ideal_spec["transition_temp_c"] == 25.0
    assert r1.human_ideal_spec["below_25c_nir_absorption_min"] == 0.80
    assert r1.human_ideal_spec["below_25c_mir_fir_emissivity_max"] == 0.20
    assert r1.human_ideal_spec["above_25c_full_solar_reflectance_min"] == 0.90
    assert r1.human_ideal_spec["above_25c_mir_fir_emissivity_min"] == 0.90


# ---------------------------------------------------------------------------
# 6. Dual-Mode CodexOpenWorldSynthesizer + AST Structural Deduplication Gate
# ---------------------------------------------------------------------------


def test_ast_dedup_gate_rejects_renamed_clones_and_accepts_distinct_physics(
    multiband_draft_fixture: SynthesizedDraft,
) -> None:
    src_a = """
import math
import numpy as np

def _transfer_step(freq_hz, thick_m, z_imp):
    w = 2.0 * math.pi * freq_hz
    kd = w * thick_m / 3000.0
    return np.cos(kd) - 1j * z_imp * np.sin(kd)

def self_test():
    val = _transfer_step(1000.0, 0.01, 1.0)
    return {'passed': bool(abs(val) > 0.0)}

def verify(candidate):
    t = float(candidate['t'])
    r = _transfer_step(500.0, t, 2.5)
    m = 0.5 - abs(r.real)
    return {'passed': m >= 0, 'primary_score': float(abs(r)), 'min_margin': float(m)}
"""
    # Exact clone with completely renamed variables, comments, and tweaked numerical constants!
    src_clone = """
import math
import numpy as np

# Completely different comment and identifiers
def _renamed_wave_calc(omega_in, layer_len, char_impedance):
    ang_f = 2.0 * math.pi * omega_in
    phase = ang_f * layer_len / 4200.0
    return np.cos(phase) - 1j * char_impedance * np.sin(phase)

def self_test():
    res_check = _renamed_wave_calc(2500.0, 0.02, 1.5)
    return {'passed': bool(abs(res_check) > 0.0)}

def verify(design_dict):
    depth = float(design_dict['d'])
    amp = _renamed_wave_calc(800.0, depth, 3.1)
    margin_val = 0.65 - abs(amp.real)
    return {'passed': margin_val >= 0, 'primary_score': float(abs(amp)), 'min_margin': float(margin_val)}
"""
    # Genuinely different physics solver (3x3 eigenvalue buckling / stiffness matrix)
    src_distinct = """
import numpy as np

def _assemble_stiffness(e_mod, area, length):
    k = np.zeros((3, 3), dtype=np.float64)
    for i in range(3):
        k[i, i] = e_mod * area / length + 0.1 * (i + 1)
        if i + 1 < 3:
            k[i, i + 1] = -0.25 * e_mod * area / length
            k[i + 1, i] = k[i, i + 1]
    return k

def self_test():
    k = _assemble_stiffness(100.0, 0.01, 1.0)
    eigvals = np.linalg.eigvalsh(k)
    return {'passed': bool(np.all(eigvals > 0.0))}

def verify(candidate):
    k = _assemble_stiffness(float(candidate['E']), float(candidate['A']), float(candidate['L']))
    ev = np.linalg.eigvalsh(k)
    lam_min = float(np.min(ev))
    m = lam_min - 0.5
    return {'passed': m >= 0, 'primary_score': lam_min, 'min_margin': m}
"""
    sim_clone = compute_ast_similarity(src_a, src_clone)
    sim_diff = compute_ast_similarity(src_a, src_distinct)
    assert sim_clone >= 0.90, f"Expected renamed clone similarity >= 0.90, got {sim_clone}"
    assert sim_diff < 0.65, f"Expected distinct solver similarity < 0.65, got {sim_diff}"
    assert compute_concept_overlap(("vo2_smart_window", "nir_switch"), ("vo2_smart_window", "nir_switch")) == 1.0
    assert compute_concept_overlap(("vo2_smart_window",), ("acoustic_helmholtz",)) == 0.0

    gate = ASTDeduplicationGate(ast_threshold=0.82, include_builtin_engines=True)
    assert gate.registry_size == 9
    r1 = gate.check_and_register("novel_wave_01", src_a, ("elastic_wave",))
    assert r1.passed is True
    r_dup = gate.check_and_register("novel_wave_02_clone", src_clone, ("elastic_wave",))
    assert r_dup.passed is False
    assert r_dup.is_duplicate is True
    assert r_dup.closest_ast_match_id == "novel_wave_01"
    r_diff = gate.check_and_register("novel_eig_03", src_distinct, ("buckling_eigen",))
    assert r_diff.passed is True

    # Built-in engine clone must be rejected!
    builtin_draft = multiband_draft_fixture
    r_builtin = gate.check(builtin_draft.verifier_source, builtin_draft.concept_tags)
    assert r_builtin.is_duplicate is True


def test_codex_open_world_synthesizer_seed_grounded_and_paper_free_modes(tmp_path: Path) -> None:
    task_a = _make_fast_track_a_task("synth_mock")
    payload = json.dumps(
        {
            "family_id": "codex_paper_free_vo2_cavity",
            "subdomain": "thermochromic_smart_window",
            "title": "Autonomous Paper-Free W-VO2 Phase-Change Cavity",
            "concept_tags": ["paper_free_autonomous", "w_doped_vo2_25c"],
            "literature_anchors": ["First-principles Drude-Lorentz & Bruggeman EMT"],
            "public_material_ids": ["Ag", "SiO2", "W_VO2"],
            "problem_statement": task_a.problem_statement,
            "candidate_schema": task_a.candidate_schema,
            "verifier_source": task_a.verifier_source,
            "low_fidelity_baseline_source": task_a.low_fidelity_baseline_source,
            "witness_solution": task_a.witness_solution,
            "witness_metrics": {"score": 1.0},
        }
    )
    mock_cmd = [sys.executable, "-c", f"import sys; _ = sys.stdin.read(); print({payload!r})"]

    # 1. Paper-free autonomous prompt & synthesis (ZERO paper/seed!)
    p_pf = build_codex_synthesis_prompt((), HardnessConfig(), 42, mode="paper_free_autonomous")
    assert "paper_free_autonomous" in p_pf
    assert "ZERO paper or external seed" in p_pf

    synth_pf = CodexOpenWorldSynthesizer(
        model="mock-gpt-6.2-sol",
        mode="paper_free_autonomous",
        track=TRACK_WHITEBOX_MULTIFIDELITY,
        verify_gates=True,
        dedup_gate=ASTDeduplicationGate(include_builtin_engines=True),
        command_template=mock_cmd,
    )
    draft_pf = synth_pf.synthesize_paper_free(seed=42)
    assert draft_pf.track == TRACK_WHITEBOX_MULTIFIDELITY
    assert draft_pf.public_materials is not None
    assert set(draft_pf.public_materials["materials"].keys()) == {"Ag", "SiO2", "W_VO2"}
    assert draft_pf.low_fidelity_baseline_source is not None
    assert draft_pf.metadata["synthesis_mode"] == "paper_free_autonomous"
    assert draft_pf.metadata["synthesis_g1_g5_passed"] is True
    assert draft_pf.metadata["ast_dedup"]["passed"] is True

    # 2. Seed-grounded synthesis from a real Human-Scientist Grand Challenge (`human_win_01`)
    gs_win = get_golden_seed_by_id("human_win_01")
    assert gs_win is not None
    p_sg = build_codex_synthesis_prompt((), HardnessConfig(), 42, mode="seed_grounded", golden_seed=gs_win)
    assert "human_win_01" in p_sg
    assert "25.0" in p_sg

    synth_sg = CodexOpenWorldSynthesizer(
        model="mock-gpt-6.2-sol",
        mode="seed_grounded",
        track=TRACK_WHITEBOX_MULTIFIDELITY,
        verify_gates=True,
        command_template=mock_cmd,
    )
    draft_sg = synth_sg.synthesize_from_seed(gs_win, seed=99)
    assert draft_sg.metadata["golden_seed_id"] == "human_win_01"
    assert draft_sg.metadata["golden_seed_origin"] == "human_scientist_direct"

    # 3. Factory integration with Track A + AST dedup + Harbor export!
    def _clone_hook(concepts, hardness, seed) -> SynthesizedDraft:
        return draft_pf

    factory = OpenWorldMetamaterialFactory(
        bare_probe=HeuristicBareProber(),
        track=TRACK_WHITEBOX_MULTIFIDELITY,
        secondary_budget_calls=50,
        enable_ast_dedup=True,
        max_rounds=0,
        bare_shots=2,
        audit_random_samples=24,
        local_opt_budget=8,
        blackbox_budget_full=10,
        external_hooks={"h_a": _clone_hook, "h_b": _clone_hook},
    )
    harbor_dir = tmp_path / "factory_harbor"
    bench = factory.generate_benchmark(
        num_tasks=2,
        families=["h_a", "h_b"],
        harbor_output_dir=harbor_dir,
    )
    # Second identical hook MUST be deduplicated (either digest or AST), so only 1 task accepted!
    assert bench.total_tasks == 1
    assert bench.rejected_count >= 1
    assert bench.tasks[0].track == TRACK_WHITEBOX_MULTIFIDELITY
    assert bench.tasks[0].difficulty_profile.secondary_budget_calls == 50
    val = validate_harbor_task_dir(harbor_dir / bench.tasks[0].task_id, bench.tasks[0].witness_solution)
    assert val.passed is True


# ---------------------------------------------------------------------------
# 7. Hardened Regression Tests (Security, Leakage, Physics Parity, Dedup, Track B)
# ---------------------------------------------------------------------------


def test_harbor_hardened_nonfinite_short_witness_track_b_and_cleanup(tmp_path: Path) -> None:
    task_a = _make_fast_track_a_task("harbor_hardened_001")
    tdir = export_harbor_task(task_a, tmp_path / "hb")

    # 1. Non-finite JSON (`NaN` / `Infinity`) in candidate.json MUST be rejected with reward=0.0
    app_nan = tmp_path / "app_nan"
    log_nan = tmp_path / "log_nan"
    app_nan.mkdir(); log_nan.mkdir()
    (app_nan / "candidate.json").write_text('{"x": NaN, "y": 0.29}', encoding="utf-8")
    env = {
        **os.environ,
        "HARBOR_APP_DIR": str(app_nan),
        "HARBOR_VERIFIER_LOG_DIR": str(log_nan),
        "HARBOR_PYTHON": os.path.abspath(sys.executable),
    }
    assert subprocess.run(["bash", str(tdir / "tests" / "test.sh")], env=env, check=False).returncode == 0
    assert float((log_nan / "reward.txt").read_text(encoding="utf-8").strip()) == 0.0
    tel = json.loads((log_nan / "reward.json").read_text(encoding="utf-8"))
    assert tel["passed"] is False
    assert any("Non-finite" in r for r in tel["reasons"])

    # 2. Nested subdirectories inside solution/ MUST be removed on re-export with include_oracle_solution=False
    (tdir / "solution" / "nested").mkdir(parents=True)
    (tdir / "solution" / "nested" / "stale.sh").write_text("echo leak\n", encoding="utf-8")
    export_harbor_task(task_a, tmp_path / "hb", include_oracle_solution=False)
    assert not (tdir / "solution").exists()

    # 3. Short witness (<24 chars) & whitespace-reformatted witness leakage MUST be detected!
    inst = tdir / "instruction.md"
    orig_inst = inst.read_text(encoding="utf-8")
    inst.write_text(orig_inst + '\nHint: {\n    "y": 0.29,\n    "x": 0.73\n}\n', encoding="utf-8")
    val_short = validate_harbor_task_dir(tdir, witness_solution=task_a.witness_solution)
    assert val_short.passed is False
    assert val_short.leakage_free is False
    inst.write_text(orig_inst, encoding="utf-8")

    # 4. Non-executable tests/test.sh MUST fail validation
    test_sh = tdir / "tests" / "test.sh"
    test_sh.chmod(0o644)
    val_noexec = validate_harbor_task_dir(tdir, witness_solution=task_a.witness_solution)
    assert val_noexec.passed is False
    assert any("not executable" in e for e in val_noexec.errors)
    test_sh.chmod(0o755)

    # 5. Track B instruction.md leaking Track A white-box promises MUST fail validation
    tdir_b = export_harbor_task(task_a, tmp_path / "hb_b", track_override=TRACK_BLACKBOX_DISCOVERY)
    inst_b = tdir_b / "instruction.md"
    inst_b.write_text(
        inst_b.read_text(encoding="utf-8") + "\nSee /app/public_materials.json for exact constants.\n",
        encoding="utf-8",
    )
    val_b_leak = validate_harbor_task_dir(tdir_b, witness_solution=task_a.witness_solution)
    assert val_b_leak.passed is False
    assert any("/app/public_materials.json" in e for e in val_b_leak.errors)


def test_public_materials_pani_3color_and_dispersion_conventions_parity(
    multiband_draft_fixture: SynthesizedDraft,
) -> None:
    from metron.generator.public_materials import DISPERSION_CONVENTIONS

    # PANI must support all 3 camouflage states (woodland/snow/desert) + bleached/colored causally
    lams = np.linspace(0.38, 20.0, 80)
    for st in ("bleached", "woodland", "snow", "desert", "colored"):
        eps = eval_optical_permittivity("PANI", lams, ec_state=st)
        assert np.all(np.isfinite(eps))
        assert np.all(np.imag(eps) >= -1e-12), f"PANI[{st}] violated passivity"

    # DISPERSION_CONVENTIONS must transparently document Si/Ge interband edge & symmetric 3D Bruggeman
    assert "interband_edge_um" in DISPERSION_CONVENTIONS["sellmeier_phonon_dielectric"]
    assert "Bruggeman" in DISPERSION_CONVENTIONS["thermochromic_mott_mixing"]
    assert "2 - 3*f_m" in DISPERSION_CONVENTIONS["thermochromic_mott_mixing"]

    # multiband_emc verifier & low-fidelity baseline must match public_materials photon-energy constant verbatim
    draft_a = upgrade_multiband_emc_to_track_a(multiband_draft_fixture)
    assert "1.239841984" in draft_a.verifier_source
    assert draft_a.low_fidelity_baseline_source is not None
    assert "1.239841984" in draft_a.low_fidelity_baseline_source
    assert "1.239841984" in draft_a.problem_statement


def test_dedup_registers_all_9_retained_builtin_engines(
    multiband_draft_fixture: SynthesizedDraft,
) -> None:
    gate = ASTDeduplicationGate(ast_threshold=0.82, include_builtin_engines=True)
    # 6 Frontier v2 engines + 2 Track A White-Box 2D RCWA engines + 1 Track A PDE skfem engine = 9 built-in templates
    assert gate.registry_size == 9
    rep = gate.check(
        multiband_draft_fixture.verifier_source,
        multiband_draft_fixture.concept_tags,
        subdomain=multiband_draft_fixture.subdomain,
    )
    assert rep.is_duplicate is True
    assert rep.closest_ast_match_id == "builtin:multiband_photonic_thermal_rf_metasurface"
    assert "builtin:wb2d_01_human_mil_03_angular_thermal" in gate._entries
    assert "builtin:wb2d_02_human_rad_01_adaptive_cooler" in gate._entries
    assert "builtin:pde_01_thermal_fluid_heatsink" in gate._entries


def test_external_solvers_rejects_discontinuous_and_crosschecks_abeles_vs_redheffer(
    multiband_draft_fixture: SynthesizedDraft,
) -> None:
    # 1. Abeles vs Redheffer independent cross-check + non-tautological lossless R+T=1
    xval = cross_validate_task_physics(multiband_draft_fixture, multiband_draft_fixture.witness_solution)
    assert xval["passed"] is True
    ab = xval["checks"]["independent_abeles_tmm_reciprocity"]
    assert ab["max_energy_conservation_err"] < 1e-9
    assert ab["max_abeles_vs_redheffer_err"] < 1e-6
    assert ab["max_lorentz_reciprocity_err"] < 1e-8

    # 2. Discontinuous step verifier MUST FAIL twoscale_fd_convergence!
    disc_verifier = (
        "def self_test():\n    return {'passed': True}\n"
        "def verify(c):\n"
        "    x = float(c.get('x', 0.5))\n"
        "    score = 1.0 if x < 0.5015 else -50.0\n"
        "    m = 0.1 if abs(x - 0.5) < 0.01 else -1.0\n"
        "    return {'passed': m >= 0, 'primary_score': score, 'min_margin': m, 'metrics': {'r_val': 0.5}, 'margins': {'m': m}, 'descriptors': {}}\n"
    )
    sx = {"type": "object", "required": ["x"], "properties": {"x": {"type": "number", "minimum": 0.0, "maximum": 1.0}}}
    xval_bad = cross_validate_task_physics(
        {"verifier_source": disc_verifier, "candidate_schema": sx, "subdomain": "photonics", "witness_solution": {"x": 0.5}},
        {"x": 0.5},
    )
    assert xval_bad["checks"]["twoscale_fd_convergence"]["passed"] is False
    assert xval_bad["passed"] is False


def test_low_fidelity_ast_safety_and_backward_synth_track_b_isolation() -> None:
    from metron.generator.backward_synth import BackwardHardnessSynthesizer
    from metron.generator.codex_auditor import _smoke_test_low_fidelity_baseline
    from metron.generator.schema import CodexAuditReport

    # 1. _smoke_test_low_fidelity_baseline MUST reject unsafe imports/calls/jargon BEFORE execution!
    ok_os, err_os = _smoke_test_low_fidelity_baseline(
        "import os\ndef evaluate_low_fidelity(c): return {'cwd': os.getcwd()}\n", {"x": 0.7}
    )
    assert ok_os is False and err_os is not None and "os" in err_os

    ok_eval, err_eval = _smoke_test_low_fidelity_baseline(
        "def evaluate_low_fidelity(c): return {'v': eval('1+1')}\n", {"x": 0.7}
    )
    assert ok_eval is False and err_eval is not None and "eval" in err_eval

    ok_jargon, err_jargon = _smoke_test_low_fidelity_baseline(
        "# Metron internal baseline\ndef evaluate_low_fidelity(c): return {'v': 1.0}\n", {"x": 0.7}
    )
    assert ok_jargon is False and err_jargon is not None

    # 2. BackwardHardnessSynthesizer preserves draft.metadata & uses track_b_problem_statement cleanly
    task_a = _make_fast_track_a_task("bs_meta_check")
    draft = SynthesizedDraft(
        family_id="test_meta_fam",
        subdomain=task_a.subdomain,
        title=task_a.title,
        concept_tags=task_a.concept_tags,
        literature_anchors=task_a.literature_anchors,
        problem_statement="Track A statement with /app/public_materials.json and /app/low_fidelity_baseline.py.",
        candidate_schema=task_a.candidate_schema,
        verifier_source=task_a.verifier_source,
        witness_solution=task_a.witness_solution,
        witness_metrics={"score": 1.0},
        hardness=HardnessConfig(),
        metadata={
            "track_b_problem_statement": "Clean Track B black-box statement.",
            "ast_dedup": {"passed": True, "max_ast_similarity": 0.25},
            "synthesis_mode": "paper_free_autonomous",
        },
        track=TRACK_WHITEBOX_MULTIFIDELITY,
        public_material_ids=("Ag", "SiO2", "W_VO2"),
        public_materials=task_a.public_materials,
        low_fidelity_baseline_source=task_a.low_fidelity_baseline_source,
    )
    audited_stmts: list[tuple[str, str]] = []

    class _SpyAuditor:
        auditor_model = "spy"

        def audit(self, *, title, subdomain, problem_statement, candidate_schema, verifier_source, witness_report, track=TRACK_BLACKBOX_DISCOVERY, public_materials=None, low_fidelity_baseline_source=None):
            audited_stmts.append((track, problem_statement))
            return CodexAuditReport(True, 0.99, True, True, True, True)

    synth = BackwardHardnessSynthesizer(
        bare_probe=HeuristicBareProber(),
        codex_auditor=_SpyAuditor(),
        track=TRACK_BLACKBOX_DISCOVERY,
        max_rounds=0,
        bare_shots=2,
        audit_random_samples=16,
        local_opt_budget=8,
        blackbox_budget_full=10,
    )
    res = synth.synthesize(lambda c, h, s: draft, task_id="bs_track_b_test", seed=42)
    assert res.succeeded and res.task is not None
    assert res.task.problem_statement == "Clean Track B black-box statement."
    assert res.task.metadata["track_b_problem_statement"] == "Clean Track B black-box statement."
    assert res.task.metadata["ast_dedup"]["passed"] is True
    assert res.task.metadata["synthesis_mode"] == "paper_free_autonomous"
    assert audited_stmts == [(TRACK_BLACKBOX_DISCOVERY, "Clean Track B black-box statement.")]
