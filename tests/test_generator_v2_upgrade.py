"""Comprehensive deterministic verification suite for Generator v2 upgrades.

Covers:
  1. Pre-injected Human & Top-Journal Paper Golden Seeds registry & JSON loader
  2. All 6 compact (11-12 param) Frontier v2 metamaterial engines (G1-G5, self_test,
     T1 fidelity_diagnostics, T2 descriptors, malformed-input robustness)
  3. Strict Coding-Agent-calibrated `classify_difficulty_tier` (anti-inflation guarantees)
  4. Adversarial Witness-Updating Escalation loop with mocked `CodingAgentProbe`
  5. Single-family `CodexTaskAuditor` & `CodexOpenWorldSynthesizer` (mocked CLI)
  6. Portfolio Controller (`>= 75%` Advanced+Frontier enforcement) & anti-leakage split export
  7. 3-Layer RSI Bridge (`rsi_bridge.py`) integration with `HybridVerifier` & `VerifierCertificate`
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import pytest

from metron.generator import (
    DEFAULT_GOLDEN_SEEDS,
    FRONTIER_PHYSICS_FAMILIES,
    BackwardHardnessSynthesizer,
    BudgetedBlackBoxProbe,
    CodexAuditReport,
    CodexOpenWorldSynthesizer,
    CodexTaskAuditor,
    CodingAgentProbeResult,
    ConceptPrimitive,
    DifficultyTier,
    HardnessConfig,
    HeuristicBareProber,
    ObjectiveDifficultyProfile,
    OpenWorldMetamaterialFactory,
    SynthesizedDraft,
    assert_method_neutral,
    audit_verifier_package,
    classify_difficulty_tier,
    find_jargon_violations,
    get_golden_seed_by_engine,
    load_golden_seeds_json,
    run_verifier_self_test,
    run_verifier_single,
    synthesize_frontier_family,
)
from metron.generator.rsi_bridge import (
    build_rsi_escalation_plan,
    extract_rsi_alignment_summary,
    open_world_eval_to_candidate_record,
)
from metron.verifier.hybrid import HybridVerifier
from metron.verifier.schema import (
    PhysicsEnvelopeRule,
    TastePredicate,
    VerifierCertificate,
    VerifierSnapshot,
)


def _count_schema_params(schema: dict[str, Any]) -> int:
    total = 0
    for prop in schema.get("properties", {}).values():
        if prop.get("type") == "array":
            total += int(prop.get("minItems", prop.get("maxItems", 0)))
        else:
            total += 1
    return total


# ---------------------------------------------------------------------------
# 1. Golden Seeds Registry & Loader
# ---------------------------------------------------------------------------


def test_default_golden_seeds_cover_all_frontier_engines_and_json_loader(tmp_path: Path) -> None:
    assert len(DEFAULT_GOLDEN_SEEDS) == len(FRONTIER_PHYSICS_FAMILIES)
    for fam in FRONTIER_PHYSICS_FAMILIES:
        gs = get_golden_seed_by_engine(fam)
        assert gs is not None, f"Missing golden seed for engine {fam}"
        assert gs.t1_fidelity_gap
        assert len(gs.t2_taste_axes) >= 2
        assert len(gs.t3_tradeoff_axes) >= 2
        cp = gs.to_concept_primitive()
        assert cp.concept_id == gs.seed_id

    # Round-trip external golden seeds JSON
    ext_path = tmp_path / "ext_golden_seeds.json"
    ext_payload = {
        "golden_seeds": [
            {
                "seed_id": "gs_custom_topological_phonon_2026",
                "origin": "top_journal_paper",
                "title": "Topological Valley-Hall Elastic Waveguide",
                "subdomain": "elastodynamic_phononic",
                "target_engine": "viscoelastic_psv_metamaterial",
                "literature_refs": ["Topological Phononics (Nature 2026)"],
                "raw_paper_problem": "Lossless valley edge state",
                "elevation_operators": ["fidelity_elevation:viscoelastic_damping"],
                "t1_fidelity_gap": "Viscoelastic damping attenuates edge transport",
                "t2_taste_axes": ["min_feature_size"],
                "t3_tradeoff_axes": ["bandwidth_vs_attenuation"],
            }
        ]
    }
    ext_path.write_text(json.dumps(ext_payload), encoding="utf-8")
    loaded = load_golden_seeds_json(ext_path)
    assert len(loaded) == 1
    assert loaded[0].seed_id == "gs_custom_topological_phonon_2026"


# ---------------------------------------------------------------------------
# 2. Strict Coding-Agent-Calibrated Objective Difficulty Tier Classifier
# ---------------------------------------------------------------------------


def test_coding_agent_calibrated_tier_classifier_prevents_fake_t4() -> None:
    # Solved early by Coding Agent (call #2) -> MUST be demoted to T2_INTERMEDIATE (never T4!)
    early_cracked = ObjectiveDifficultyProfile(
        bare_llm_pass_at_k=0.0,
        bare_llm_shots=4,
        random_pass_rate=0.0,
        simple_opt_gap=0.50,
        perturbation_drop_rel=0.08,
        blind_opt_10call_passed=False,
        coding_agent_passed=True,
        coding_agent_first_pass=2,
        coding_agent_calls_used=10,
        calibration_mode="coding_agent_10call",
    )
    assert classify_difficulty_tier(early_cracked) == DifficultyTier.T2_INTERMEDIATE

    # Solved late by Coding Agent (call #7) while stumping bare LLM -> T3_HARD (Advanced)
    late_solved = ObjectiveDifficultyProfile(
        bare_llm_pass_at_k=0.0,
        bare_llm_shots=4,
        random_pass_rate=0.0,
        simple_opt_gap=0.45,
        perturbation_drop_rel=0.08,
        blind_opt_10call_passed=False,
        bare_10call_passed=False,
        coding_agent_passed=True,
        coding_agent_first_pass=7,
        coding_agent_calls_used=10,
        calibration_mode="coding_agent_10call",
    )
    assert classify_difficulty_tier(late_solved) == DifficultyTier.T3_HARD

    # Stumps Coding Agent across all 10 calls -> T4_FRONTIER (Frontier!)
    true_frontier = ObjectiveDifficultyProfile(
        bare_llm_pass_at_k=0.0,
        bare_llm_shots=4,
        random_pass_rate=0.0,
        simple_opt_gap=0.45,
        perturbation_drop_rel=0.08,
        blind_opt_10call_passed=False,
        bare_10call_passed=False,
        coding_agent_passed=False,
        coding_agent_calls_used=10,
        coding_agent_best_margin=-0.12,
        calibration_mode="coding_agent_10call",
    )
    assert classify_difficulty_tier(true_frontier) == DifficultyTier.T4_FRONTIER

    # Bare 10-call solved easily (call #1) -> T1_FOUNDATION
    bare_easy = ObjectiveDifficultyProfile(
        bare_llm_pass_at_k=0.0,
        bare_llm_shots=2,
        random_pass_rate=0.0,
        simple_opt_gap=0.20,
        perturbation_drop_rel=0.05,
        bare_10call_passed=True,
        bare_10call_first_pass=1,
        coding_agent_passed=True,
        coding_agent_first_pass=1,
        calibration_mode="coding_agent_10call",
    )
    assert classify_difficulty_tier(bare_easy) == DifficultyTier.T1_FOUNDATION

    # Offline mode: blind 10-call optimizer passing MUST cap tier at T2_INTERMEDIATE
    blind_easy = ObjectiveDifficultyProfile(
        bare_llm_pass_at_k=0.0,
        bare_llm_shots=4,
        random_pass_rate=0.0,
        simple_opt_gap=0.10,
        perturbation_drop_rel=0.05,
        blind_opt_10call_passed=True,
    )
    assert classify_difficulty_tier(blind_easy) == DifficultyTier.T2_INTERMEDIATE

    # Zero-call MCP infra failure (coding_agent_passed=False, calls_used=0) MUST NOT count as T4_FRONTIER!
    zero_call_infra_fail = ObjectiveDifficultyProfile(
        bare_llm_pass_at_k=0.0,
        bare_llm_shots=4,
        random_pass_rate=0.0,
        simple_opt_gap=0.05,
        perturbation_drop_rel=0.01,
        blind_opt_10call_passed=True,
        coding_agent_passed=False,
        coding_agent_calls_used=0,
        calibration_mode="coding_agent_10call",
    )
    assert classify_difficulty_tier(zero_call_infra_fail) == DifficultyTier.T2_INTERMEDIATE


def test_blackbox_mcp_standalone_process_without_pythonpath(tmp_path: Path) -> None:
    """Spawn blackbox_mcp.py directly with empty PYTHONPATH and verify MCP JSON-RPC tool round-trip & ledger."""
    import os
    import subprocess
    from metron.generator import blackbox_mcp

    verifier_src = (
        "def self_test():\n"
        "    return {'passed': True}\n"
        "def verify(candidate):\n"
        "    x = float(candidate.get('x', 0.0))\n"
        "    m = 0.25 - abs(x - 0.5)\n"
        "    return {'passed': m >= 0.0, 'primary_score': float(1.0 - abs(x - 0.5)), "
        "'min_margin': float(m), 'margins': {'x_win': float(m)}, 'metrics': {'x': x}, 'reasons': []}\n"
    )
    task_json = tmp_path / "task.json"
    task_json.write_text(
        json.dumps(
            {
                "task_id": "mcp_test_001",
                "title": "MCP Smoke",
                "subdomain": "test",
                "problem_statement": "Pick x near 0.5.",
                "candidate_schema": {
                    "type": "object",
                    "required": ["x"],
                    "properties": {"x": {"type": "number", "minimum": 0.0, "maximum": 1.0}},
                },
                "verifier_source": verifier_src,
            }
        ),
        encoding="utf-8",
    )
    ledger_path = tmp_path / "oracle_ledger.jsonl"

    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    proc = subprocess.Popen(
        [
            sys.executable,
            str(Path(blackbox_mcp.__file__).resolve()),
            "--task-json",
            str(task_json),
            "--ledger",
            str(ledger_path),
            "--max-calls",
            "2",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    assert proc.stdin is not None and proc.stdout is not None
    reqs = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "pytest", "version": "1.0"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "get_task_spec", "arguments": {}}},
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "oracle_evaluate", "arguments": {"candidate": {"x": 0.5}}},
        },
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "get_budget_status", "arguments": {}}},
    ]
    resps: dict[int, dict[str, Any]] = {}
    for r in reqs:
        proc.stdin.write(json.dumps(r) + "\n")
        proc.stdin.flush()
        if "id" in r:
            line = proc.stdout.readline()
            assert line, "Unexpected EOF from MCP server"
            obj = json.loads(line)
            resps[int(obj["id"])] = obj
    proc.stdin.close()

    stderr_txt = proc.stderr.read() if proc.stderr is not None else ""
    rc = proc.wait(timeout=15.0)
    assert rc == 0, f"MCP process failed rc={rc}: {stderr_txt}"
    assert set(resps.keys()) == {1, 2, 3, 4, 5}, f"Unexpected responses: {resps}"
    tool_names = [t["name"] for t in resps[2]["result"]["tools"]]
    assert set(tool_names) == {"get_task_spec", "get_budget_status", "oracle_evaluate"}
    eval_payload = json.loads(resps[4]["result"]["content"][0]["text"])
    assert eval_payload["passed"] is True
    assert eval_payload["call_index"] == 1
    assert eval_payload["calls_remaining"] == 1
    budget_payload = json.loads(resps[5]["result"]["content"][0]["text"])
    assert budget_payload["calls_used"] == 1
    assert budget_payload["best_passed"] is True
    ledger_rows = [json.loads(ln) for ln in ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(ledger_rows) == 1
    assert ledger_rows[0]["event"] == "eval"
    assert ledger_rows[0]["result"]["passed"] is True


# ---------------------------------------------------------------------------
# 3. Compact High-Fidelity Frontier v2 Engines: G1-G5 + T1/T2 + Edge Cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "family_id",
    [
        "grazing_flow_multimode_acoustic_metasurface",
        "multiband_photonic_thermal_rf_metasurface",
        "architected_3d_truss_buckling_metamaterial",
        "viscoelastic_psv_metamaterial",
    ],
)
def test_frontier_v2_engines_compact_5gate_and_rsi_diagnostics(family_id: str) -> None:
    draft = synthesize_frontier_family(family_id, seed=42)

    # 1. Compact parameter count (10-14 params, zero fake bloat)
    n_params = _count_schema_params(draft.candidate_schema)
    assert 10 <= n_params <= 14, f"{family_id} has {n_params} params"

    # 2. Standalone verifier & strict method neutrality
    assert "import metron" not in draft.verifier_source
    assert "from metron" not in draft.verifier_source
    assert_method_neutral(draft.title, field_name="title")
    assert_method_neutral(draft.problem_statement, field_name="problem_statement")
    assert find_jargon_violations(draft.problem_statement) == []

    # 3. Analytical/conservation self_test() (G2)
    st_ok, st_det, st_err = run_verifier_self_test(draft.verifier_source, timeout_sec=12.0)
    assert st_ok is True, f"{family_id} self_test failed: {st_err} | {st_det}"

    # 4. Full 5-gate audit (G1..G5)
    audit = audit_verifier_package(
        draft.verifier_source,
        draft.candidate_schema,
        draft.witness_solution,
        random_samples=48,
        seed=42,
        timeout_sec=20.0,
    )
    assert audit.passed is True, f"{family_id} failed 5-gate audit: {audit.reasons}"
    assert audit.trivial_pass_count == 0
    assert audit.random_pass_rate == 0.0
    assert audit.witness_margin >= 0.012

    # 5. Standardized T1 fidelity_diagnostics & T2 descriptors
    ev = run_verifier_single(draft.verifier_source, draft.witness_solution, timeout_sec=15.0)
    assert ev["ok"] is True and ev["passed"] is True
    rep = ev["report"]
    assert isinstance(rep.get("descriptors"), dict) and len(rep["descriptors"]) >= 2
    fdiag = rep.get("fidelity_diagnostics")
    assert isinstance(fdiag, dict)
    assert float(fdiag.get("rel_discrepancy", 0.0)) > 0.01

    # 6. Zero-LLM BudgetedBlackBoxProbe 10-call baseline must NOT crack it
    bb = BudgetedBlackBoxProbe(timeout_sec=20.0).run(
        draft.verifier_source,
        draft.candidate_schema,
        witness_report=rep,
        budget_fast=10,
        budget_full=20,
        seed=42,
    )
    assert bb.passed_10call is False
    assert bb.surrogate_mirage_gap > 0.01

    # 7. Edge-case malformed candidate handling (must fail cleanly, never crash)
    for bad_cand in ({}, {"bad_key": 123}, "not_a_dict"):
        bad_ev = run_verifier_single(draft.verifier_source, bad_cand, timeout_sec=10.0)  # type: ignore[arg-type]
        assert bad_ev["ok"] is True
        assert bad_ev["passed"] is False


def test_remaining_two_heavy_frontier_engines_self_test_and_schema() -> None:
    """Verify photothermal RCWA and dual-mode bistable engines compile, pass self_test, and stay compact."""
    for fam in ("photothermal_diffractive_metagrating", "bistable_multimode_snapthrough_metamaterial"):
        draft = synthesize_frontier_family(fam, seed=42)
        n_params = _count_schema_params(draft.candidate_schema)
        assert 10 <= n_params <= 14
        assert_method_neutral(draft.problem_statement)
        audit = audit_verifier_package(
            draft.verifier_source,
            draft.candidate_schema,
            draft.witness_solution,
            random_samples=32,
            seed=42,
            timeout_sec=25.0,
        )
        assert audit.passed is True, f"{fam} failed 5-gate audit: {audit.reasons}"
        assert audit.random_pass_rate == 0.0
        ev = run_verifier_single(draft.verifier_source, draft.witness_solution, timeout_sec=15.0)
        assert ev["passed"] is True
        assert float(ev["report"]["fidelity_diagnostics"]["rel_discrepancy"]) > 0.01


# ---------------------------------------------------------------------------
# 4. Adversarial Witness-Updating Escalation (Mock CodingAgentProbe)
# ---------------------------------------------------------------------------


def test_adversarial_witness_updating_escalation_adopts_probe_breakthrough() -> None:
    """If CodingAgentProbe passes Round 0 early, synthesizer harvests `incumbent_witness`,
    tightens hardness, and stumps the probe in Round 1 to achieve verified T4_FRONTIER!
    """
    calls_seen: list[int] = []

    class MockCodingAgentProbe:
        backend_name = "mock_codex_ruler_10call"

        def evaluate_task(
            self,
            *,
            task_id: str,
            title: str,
            subdomain: str,
            problem_statement: str,
            candidate_schema: dict[str, Any],
            verifier_source: str,
            mode: str = "tier2_coding_agent",
            max_calls: int = 10,
        ) -> CodingAgentProbeResult:
            calls_seen.append(len(calls_seen))
            if len(calls_seen) == 1:
                # Round 0: pretend Coding Agent cracked it on call #2 with a valid candidate
                return CodingAgentProbeResult(
                    mode=mode,
                    model="mock-gpt-6.2-sol",
                    reasoning_effort="high",
                    max_calls=max_calls,
                    passed=True,
                    calls_used=10,
                    first_pass_call=2,
                    best_min_margin=0.04,
                    best_primary_score=0.95,
                    best_candidate={
                        "open_area_frac": 0.40,
                        "depth_mm": 40.0,
                        "porosity_ratio": 0.05,
                        "d_pores_mm": [0.6, 0.8, 1.0, 1.2],
                        "l_coils_mm": [75.0, 105.0, 135.0, 165.0],
                    },
                )
            # Round 1 (after aggressive escalation): Coding Agent is STUMPED!
            return CodingAgentProbeResult(
                mode=mode,
                model="mock-gpt-6.2-sol",
                reasoning_effort="high",
                max_calls=max_calls,
                passed=False,
                calls_used=10,
                first_pass_call=None,
                best_min_margin=-0.09,
                best_primary_score=0.25,
                best_candidate=None,
            )

    synth = BackwardHardnessSynthesizer(
        bare_probe=HeuristicBareProber(),
        coding_agent_probe=MockCodingAgentProbe(),
        target_tier=DifficultyTier.T4_FRONTIER,
        max_rounds=2,
        bare_shots=2,
        audit_random_samples=24,
        local_opt_budget=12,
        blackbox_budget_full=16,
    )
    res = synth.synthesize(
        "grazing_flow_multimode_acoustic_metasurface",
        task_id="owm_adv_esc_001",
        seed=42,
        initial_hardness=HardnessConfig(hardness_level=1, target_tightness=0.88, perturbation_frac=0.045, n_coupled_objectives=4),
    )

    assert res.succeeded is True
    assert res.target_reached is True
    assert res.task is not None
    assert len(res.rounds) == 2
    assert res.rounds[0].coding_agent_passed is True
    assert res.rounds[0].tier == DifficultyTier.T2_INTERMEDIATE
    assert res.rounds[0].witness_upgraded_from_probe is True
    assert res.rounds[0].action == "escalate_with_adopted_witness"
    assert res.rounds[1].hardness.target_tightness > res.rounds[0].hardness.target_tightness
    assert res.rounds[1].coding_agent_passed is False
    assert res.task.tier == DifficultyTier.T4_FRONTIER
    assert res.task.difficulty_profile.coding_agent_passed is False
    # Verify preserve_physics_instance kept the EXACT same operating frequency band & Mach across Round 0 -> Round 1!
    assert res.rounds[1].hardness.hardness_level == res.rounds[0].hardness.hardness_level
    assert res.rounds[1].hardness.de_cliche_seed == res.rounds[0].hardness.de_cliche_seed
    r0_draft = synthesize_frontier_family(
        "grazing_flow_multimode_acoustic_metasurface",
        hardness=res.rounds[0].hardness,
        seed=42,
    )
    assert res.task.title.split("(")[1].split(")")[0] == r0_draft.title.split("(")[1].split(")")[0]


# ---------------------------------------------------------------------------
# 5. CodexTaskAuditor & CodexOpenWorldSynthesizer (Mocked CLI)
# ---------------------------------------------------------------------------


def test_codex_task_auditor_and_open_world_synthesizer_mocked_cli() -> None:
    good_audit_json = json.dumps(
        {
            "approved": True,
            "quality_score": 0.93,
            "physics_valid": True,
            "fair_specification": True,
            "schema_consistent": True,
            "rsi_aligned": True,
            "issues": [],
            "suggestions": ["Consider testing oblique Mach=0.15"],
            "summary": "Physically rigorous, fair, compact, and RSI-aligned.",
        }
    )
    auditor = CodexTaskAuditor(
        model="mock-gpt-6.2-sol",
        command_template=[sys.executable, "-c", f"import sys; _ = sys.stdin.read(); print({good_audit_json!r})"],
    )
    rep = auditor.audit(
        title="Test Metasurface",
        subdomain="photonic_diffractive",
        problem_statement="Clean physics problem.",
        candidate_schema={"type": "object", "properties": {"x": {"type": "number", "minimum": 0, "maximum": 1}}},
        verifier_source="def self_test(): return True\ndef verify(c): return {'passed': True}\n",
        witness_report={"passed": True, "primary_score": 0.85, "min_margin": 0.03},
    )
    assert isinstance(rep, CodexAuditReport)
    assert rep.approved is True
    assert rep.quality_score == pytest.approx(0.93)
    assert rep.rsi_aligned is True

    # Fail-closed when CLI returns unparseable garbage
    bad_auditor = CodexTaskAuditor(
        model="mock-gpt-6.2-sol",
        command_template=[sys.executable, "-c", "import sys; _ = sys.stdin.read(); print('not json')"],
    )
    bad_rep = bad_auditor.audit(
        title="Test", subdomain="photonic", problem_statement="P",
        candidate_schema={}, verifier_source="", witness_report={},
    )
    assert bad_rep.approved is False
    assert len(bad_rep.issues) >= 1

    # Mocked CodexOpenWorldSynthesizer producing a standalone G1-G5 passing draft
    verifier_src = (
        "import math\n"
        "def self_test():\n"
        "    return {'passed': abs(math.sin(0.5)**2 + math.cos(0.5)**2 - 1.0) < 1e-12}\n"
        "def verify(candidate):\n"
        "    x = float(candidate['x']); y = float(candidate['y'])\n"
        "    d2 = (x - 0.72)**2 + (y - 0.31)**2\n"
        "    m = (0.04**2 - d2) / (0.04**2)\n"
        "    return {'passed': bool(m >= 0), 'primary_score': float(1.0 - math.sqrt(d2)), "
        "'min_margin': float(m), 'margins': {'ball': float(m)}, 'metrics': {'d': float(math.sqrt(d2))}, "
        "'descriptors': {'x': x, 'y': y}, "
        "'fidelity_diagnostics': {'mechanism': 'mock', 'rel_discrepancy': 0.15}, 'reasons': []}\n"
    )
    synth_payload = json.dumps(
        {
            "family_id": "codex_custom_cavity",
            "subdomain": "photonic_diffractive",
            "title": "Novel Coupled Photonic Cavity",
            "concept_tags": ["coupled_cavity"],
            "literature_anchors": ["Novel Optics (2026)"],
            "problem_statement": "Design a 2-parameter coupled cavity with continuous x, y in [0, 1].",
            "candidate_schema": {
                "type": "object",
                "required": ["x", "y"],
                "properties": {
                    "x": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "y": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                },
            },
            "verifier_source": verifier_src,
            "witness_solution": {"x": 0.72, "y": 0.31},
            "witness_metrics": {"score": 1.0},
        }
    )
    codex_synth = CodexOpenWorldSynthesizer(
        model="mock-gpt-6.2-sol",
        command_template=[sys.executable, "-c", f"import sys; _ = sys.stdin.read(); print({synth_payload!r})"],
    )
    draft = codex_synth(
        (ConceptPrimitive("c1", "photonic_diffractive", "Cavity", ("p1",), ("o1",), ("f1",), "Ref 2026"),),
        HardnessConfig(),
        42,
    )
    assert isinstance(draft, SynthesizedDraft)
    aud = audit_verifier_package(draft.verifier_source, draft.candidate_schema, draft.witness_solution, random_samples=32)
    assert aud.passed is True


# ---------------------------------------------------------------------------
# 6. Portfolio Controller (>= 75% Advanced+Frontier) & 3-Layer RSI Bridge
# ---------------------------------------------------------------------------


def test_portfolio_controller_75pct_and_rsi_bridge_hybrid_verifier(tmp_path: Path) -> None:
    """Verify >=75% Advanced+Frontier portfolio tracking, split export, AND seamless HybridVerifier RSI bridge."""
    # Fast custom hook emitting unique smooth tasks so portfolio test runs in <2s
    def make_fast_hook(center_x: float, center_y: float):
        def _hook(concepts: tuple[ConceptPrimitive, ...], hardness: HardnessConfig, seed: int) -> SynthesizedDraft:
            r = 0.05 * (1.0 - 0.35 * min(hardness.target_tightness, 0.95))
            vsrc = (
                "import math\n"
                "def self_test():\n"
                "    return {'passed': abs(math.sin(0.7)**2 + math.cos(0.7)**2 - 1.0) < 1e-12}\n"
                "def verify(candidate):\n"
                "    x = float(candidate['x']); y = float(candidate['y'])\n"
                f"    d2 = (x - {center_x})**2 + (y - {center_y})**2\n"
                f"    m = ({r}**2 - d2) / ({r}**2)\n"
                "    return {'passed': bool(m >= 0), 'primary_score': float(2.0 - math.sqrt(d2)), "
                "'nominal_score': float(2.1 - math.sqrt(d2)), 'worst_case_score': float(2.0 - math.sqrt(d2)), "
                "'min_margin': float(m), 'margins': {'c1': float(m), 'c2': float(m+0.1), 'c3': float(m+0.2), 'c4': float(m+0.3)}, "
                "'metrics': {'dist': float(math.sqrt(d2)), 'layer_count': 6.0}, "
                "'descriptors': {'layer_count': 6, 'min_cd_um': 0.085, 'total_thickness_um': 2.4}, "
                "'fidelity_diagnostics': {'mechanism': 'mock_t1_gap', 'low_fid_score': 2.3, 'high_fid_score': float(2.0 - math.sqrt(d2)), 'rel_discrepancy': 0.14, 'low_fid_would_pass': True, 'high_fid_passed': bool(m >= 0)}, "
                "'reasons': [] if m >= 0 else ['outside feasible ball']}\n"
            )
            return SynthesizedDraft(
                family_id=f"hook_{seed}",
                subdomain="photonic_diffractive",
                title=f"Synthetic Frontier Cavity #{seed}",
                concept_tags=("coupled_cavity",),
                literature_anchors=("Ref (2026)",),
                problem_statement=f"Design continuous x, y in [0, 1] for cavity seed {seed}.",
                candidate_schema={
                    "type": "object",
                    "required": ["x", "y"],
                    "properties": {
                        "x": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        "y": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    },
                },
                verifier_source=vsrc,
                witness_solution={"x": center_x, "y": center_y},
                witness_metrics={"score": 2.0},
                hardness=hardness,
            )
        return _hook

    class MixedCodingAgentProbe:
        backend_name = "mock_mixed_ruler"
        idx = 0

        def evaluate_task(self, **kwargs: Any) -> CodingAgentProbeResult:
            self.idx += 1
            # Task 1: cracked early (T2); Tasks 2, 3, 4: stumped (T4_FRONTIER) -> 75% Advanced+Frontier!
            if self.idx == 1:
                return CodingAgentProbeResult(
                    mode="tier2_coding_agent", model="gpt-6.2-sol", reasoning_effort="high",
                    max_calls=10, passed=True, calls_used=10, first_pass_call=3,
                    best_min_margin=0.02, best_primary_score=1.98, best_candidate=None,
                )
            return CodingAgentProbeResult(
                mode="tier2_coding_agent", model="gpt-6.2-sol", reasoning_effort="high",
                max_calls=10, passed=False, calls_used=10, first_pass_call=None,
                best_min_margin=-0.15, best_primary_score=1.50, best_candidate=None,
            )

    hooks = {
        "h1": make_fast_hook(0.21, 0.77),
        "h2": make_fast_hook(0.73, 0.29),
        "h3": make_fast_hook(0.84, 0.81),
        "h4": make_fast_hook(0.17, 0.23),
    }
    factory = OpenWorldMetamaterialFactory(
        bare_probe=HeuristicBareProber(),
        coding_agent_probe=MixedCodingAgentProbe(),
        target_tier=DifficultyTier.T4_FRONTIER,
        min_advanced_frontier_ratio=0.75,
        max_rounds=0,
        bare_shots=2,
        audit_random_samples=24,
        local_opt_budget=10,
        blackbox_budget_full=12,
        external_hooks=hooks,
    )
    out_dir = tmp_path / "portfolio_v2"
    bench = factory.generate_benchmark(
        num_tasks=4,
        families=["h1", "h2", "h3", "h4"],
        enforce_min_advanced_frontier=True,
        output_dir=out_dir,
    )

    assert bench.total_tasks == 4
    assert bench.advanced_frontier_count == 3
    assert bench.advanced_frontier_ratio == pytest.approx(0.75)
    assert bench.metadata["portfolio_target_met"] is True
    assert bench.coding_agent_stump_count == 3
    assert bench.coding_agent_stump_rate == pytest.approx(0.75)
    assert "witness_solution" not in (out_dir / "benchmark.json").read_text(encoding="utf-8")
    summary_md = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert "75.0%" in summary_md
    assert "STUMPED" in summary_md

    # Test 3-Layer RSI Bridge on the Frontier task!
    t_front = bench.tasks[1]
    rsi_sum = extract_rsi_alignment_summary(t_front)
    assert rsi_sum["rsi_fully_aligned"] is True
    assert rsi_sum["t1_rel_discrepancy"] == pytest.approx(0.14)

    cand_rec = open_world_eval_to_candidate_record(
        t_front,
        t_front.witness_solution,
        {"ok": True, "report": t_front.witness_report},
    )
    assert cand_rec.domain_id == t_front.subdomain
    assert cand_rec.descriptors["layer_count"] == 6
    # Exact reference oracle evaluation has 0.0 unexplained error against itself (no false CORE_F06!),
    # while preserving low-fidelity mirage gap in metadata and propagating it for surrogate-tier records.
    assert cand_rec.oracle_discrepancy_rel == pytest.approx(0.0)
    assert cand_rec.metadata["low_fid_surrogate_discrepancy_rel"] == pytest.approx(0.14)

    # Default V0 HybridVerifier (max_surrogate_discrepancy_rel=0.15) MUST admit the exact passing witness
    # even when the low-fid mirage discrepancy is large (> 0.15)!
    v0_default = VerifierSnapshot(version_id="V0_default", generation=0, parent_version_id=None)
    assert HybridVerifier(v0_default).evaluate(cand_rec).verdict == "ADMITTED"

    # Surrogate-tier evaluation inherits the low-fid discrepancy and triggers ESCALATE_TO_ORACLE if > envelope!
    surr_rec = open_world_eval_to_candidate_record(
        t_front,
        t_front.witness_solution,
        {"ok": True, "report": {**t_front.witness_report, "fidelity_diagnostics": {"mechanism": "mock", "rel_discrepancy": 0.28}}},
        oracle_fidelity_tier="surrogate",
    )
    assert surr_rec.oracle_discrepancy_rel == pytest.approx(0.28)
    surr_cert = HybridVerifier(v0_default).evaluate(surr_rec)
    assert surr_cert.verdict == "ESCALATE_TO_ORACLE"
    assert surr_cert.recommended_actor_target == "exec_tools"

    # Feed exact CandidateRecord straight into Metron v2's HybridVerifier with a T2 human taste predicate!
    v_snap = VerifierSnapshot(
        version_id="V1_test",
        generation=1,
        parent_version_id=None,
        t1_envelopes=(PhysicsEnvelopeRule(rule_id="t1_disc", domain_id="*", max_surrogate_discrepancy_rel=0.15),),
        t2_predicates=(
            TastePredicate(
                predicate_id="taste_max_layers",
                field="layer_count",
                op="<=",
                value=5,  # witness has 6 layers -> HybridVerifier T2 should cleanly reject!
                description="Lab sputtering cap <= 5 layers",
            ),
        ),
    )
    hyb = HybridVerifier(v_snap)
    cert = hyb.evaluate(cand_rec)
    assert isinstance(cert, VerifierCertificate)
    assert cert.verdict == "REJECTED_T2_TASTE"
    assert cert.recommended_actor_target == "exec_policy_feasible"

    # End-to-end Stream 1 + Stream 2 DualEvolutionLoop closed loop on a real Frontier v2 task (mirage > 0.15)!
    from metron.actor.harness import ActorHarnessSnapshot
    from metron.loop.rsi_loop import DualEvolutionLoop
    from metron.verifier.schema import HumanFeedback

    real_draft = synthesize_frontier_family("grazing_flow_multimode_acoustic_metasurface", seed=42)
    real_eval = run_verifier_single(real_draft.verifier_source, real_draft.witness_solution, skip_ast_check=True)
    real_wrep = real_eval["report"]
    assert real_wrep["passed"] is True
    assert float(real_wrep["fidelity_diagnostics"]["rel_discrepancy"]) > 0.15

    from metron.generator import OpenWorldTask, VerifierAuditReport

    real_task = OpenWorldTask(
        task_id="ow_e2e_dual_001",
        title=real_draft.title,
        subdomain=real_draft.subdomain,
        concept_tags=real_draft.concept_tags,
        literature_anchors=real_draft.literature_anchors,
        problem_statement=real_draft.problem_statement,
        candidate_schema=real_draft.candidate_schema,
        verifier_source=real_draft.verifier_source,
        witness_solution=real_draft.witness_solution,
        witness_report=real_wrep,
        audit_report=VerifierAuditReport(True, True, True, True, True, 0.0, float(real_wrep["min_margin"])),
        difficulty_profile=ObjectiveDifficultyProfile(0.0, 4, 0.0, 0.4, 0.05),
        tier=DifficultyTier.T4_FRONTIER,
        metadata={"family_id": real_draft.family_id, "hardness": real_draft.hardness.to_dict()},
    )
    real_exact_rec = open_world_eval_to_candidate_record(real_task, real_draft.witness_solution, real_eval)
    assert HybridVerifier(v0_default).evaluate(real_exact_rec).verdict == "ADMITTED"

    h0 = ActorHarnessSnapshot(
        harness_id="H0_e2e", generation=0, parent_harness_id=None,
        aligned_verifier_version=v0_default.version_id, aligned_verifier_digest=v0_default.digest,
    )
    pore_val = float(real_exact_rec.descriptors["min_pore_mm"])
    fb_taste = HumanFeedback(
        feedback_id="fb_real_pore_001",
        round_index=1,
        domain_id=real_task.subdomain,
        kind="critique",
        candidate_ids=(real_exact_rec.candidate_id,),
        human_approved=False,
        rationale="Require larger SLA pore diameter.",
        extracted_rules=(
            {"field": "min_pore_mm", "op": ">=", "value": round(pore_val + 0.10, 4), "description": "SLA min pore"},
        ),
    )
    _, v1_real, round_rec = DualEvolutionLoop(max_actor_steps_per_round=1).run_round(
        round_index=1,
        frontier_task_ids=[real_task.task_id],
        anchor_task_ids=[],
        harness=h0,
        verifier=v0_default,
        solve_fn=lambda h, tids: {tids[0]: real_exact_rec},
        new_human_feedback=[fb_taste],
        feedback_candidates={real_exact_rec.candidate_id: real_exact_rec},
    )
    assert round_rec.verifier_adopted is True
    assert round_rec.signal_route.dominant_verdict == "REJECTED_T2_TASTE"
    assert round_rec.signal_route.target_substrate == "exec_policy"
    assert round_rec.signal_route.policy_subkind == "feasible_projection"
    assert round_rec.blindspot_signal is not None
    assert "human_taste_constraint" in round_rec.blindspot_signal.recommended_generator_axes
    esc_from_loop = build_rsi_escalation_plan(real_task, blindspot_signal=round_rec.blindspot_signal)
    assert "verifier_t2_taste_predicate_tightening" in esc_from_loop.trigger_reasons

    # Translate Actor breakthrough + VerifierCertificate back into next-round escalation plan
    plan = build_rsi_escalation_plan(
        t_front,
        actor_outcomes=[{"passed": True, "primary_score": 2.05, "candidate": {"x": 0.731, "y": 0.289}}],
        verifier_certificates=[cert],
    )
    assert plan.incumbent_witness == {"x": 0.731, "y": 0.289}
    assert plan.next_hardness.target_tightness > float(t_front.metadata["hardness"]["target_tightness"])
    assert "adopt_superior_actor_witness" in plan.trigger_reasons
    assert "verifier_t2_taste_predicate_tightening" in plan.trigger_reasons


def test_schema_none_calls_used_strict_json_overflow_and_layer3_blindspot_signal() -> None:
    """Verify edge-case None `coding_agent_calls_used`, strict JSON overflow safety, and Layer 3 `FrontierBlindspotSignal`."""
    from metron.generator import OpenWorldBenchmark, OpenWorldTask, VerifierAuditReport
    from metron.generator.engines import (
        architected_3d_truss,
        bistable_multimode,
        grazing_flow_acoustic,
        multiband_emc,
        photothermal_rcwa,
        viscoelastic_psv,
    )
    from metron.loop.rsi_loop import FrontierBlindspotSignal

    # 1. `coding_agent_calls_used=None` must not raise TypeError in benchmark properties
    dummy_audit = VerifierAuditReport(
        g1_ast_safe=True, g2_self_test_passed=True, g3_witness_passed=True,
        g4_trivial_rejected=True, g5_neighborhood_smooth=True,
        random_pass_rate=0.0, witness_margin=0.05,
    )
    prof_none = ObjectiveDifficultyProfile(
        bare_llm_pass_at_k=0.0, bare_llm_shots=4, random_pass_rate=0.0,
        simple_opt_gap=0.3, perturbation_drop_rel=0.05,
        coding_agent_passed=False, coding_agent_calls_used=None,
    )
    t_edge = OpenWorldTask(
        task_id="ow_edge_001",
        title="Edge Case Acoustic Silencer",
        subdomain="acoustic_aero_metasurface",
        concept_tags=("test",),
        literature_anchors=("Ref (2026)",),
        problem_statement="Design a compact acoustic silencer.",
        candidate_schema={"type": "object", "properties": {"x": {"type": "number", "minimum": 0, "maximum": 1}}},
        verifier_source="def self_test(): return {'passed': True}\ndef verify(c): return {'passed': False}\n",
        witness_solution={"x": 0.5},
        witness_report={"passed": True, "primary_score": 1.0},
        audit_report=dummy_audit,
        difficulty_profile=prof_none,
        tier=DifficultyTier.T4_FRONTIER,
        metadata={"family_id": "grazing_flow_multimode_acoustic_metasurface"},
    )
    bench = OpenWorldBenchmark(
        benchmark_id="edge", name="Edge", version="2.0.0", tasks=(t_edge,),
        metadata={"secret_witness_cache": {"x": 0.5}, "keep_me": True},
    )
    assert bench.coding_agent_evaluated_count == 0
    assert bench.coding_agent_stump_count == 0
    assert bench.coding_agent_stump_rate is None
    pub = bench.to_public_dict()
    assert "secret_witness_cache" not in pub["metadata"]
    assert pub["metadata"]["keep_me"] is True

    # Timeout transparency in render_markdown()
    prof_to = ObjectiveDifficultyProfile(
        bare_llm_pass_at_k=0.0, bare_llm_shots=4, random_pass_rate=0.0,
        simple_opt_gap=0.3, perturbation_drop_rel=0.05,
        coding_agent_passed=False, coding_agent_calls_used=3,
        coding_agent_best_margin=-0.12, coding_agent_timed_out=True, coding_agent_wall_sec=600.0,
    )
    t_to = OpenWorldTask(
        task_id="ow_edge_to", title="Timeout Acoustic Silencer", subdomain="acoustic_aero_metasurface",
        concept_tags=("test",), literature_anchors=("Ref (2026)",),
        problem_statement="Design a compact acoustic silencer.",
        candidate_schema={"type": "object", "properties": {"x": {"type": "number", "minimum": 0, "maximum": 1}}},
        verifier_source="def self_test(): return {'passed': True}\ndef verify(c): return {'passed': False}\n",
        witness_solution={"x": 0.5}, witness_report={"passed": True, "primary_score": 1.0},
        audit_report=dummy_audit, difficulty_profile=prof_to, tier=DifficultyTier.T4_FRONTIER,
    )
    md_to = OpenWorldBenchmark(benchmark_id="to", name="TO", version="2.0.0", tasks=(t_to,)).render_markdown()
    assert "TIMEOUT (3c, m=-0.120)" in md_to

    # 2. Layer 3 `FrontierBlindspotSignal` seamlessly drives Generator v2 `build_rsi_escalation_plan`
    sig = FrontierBlindspotSignal(
        round_index=1,
        solved_task_ids=("ow_edge_001",),
        unsolved_task_ids=(),
        dominant_verdict="REJECTED_T1_PHYSICS",
        recommended_generator_axes=("physics_fidelity_trap", "human_taste_constraint"),
        max_observed_discrepancy_rel=0.14,
    )
    plan = build_rsi_escalation_plan(t_edge, blindspot_signal=sig)
    assert "actor_solved_frontier_tighten_pareto" in plan.trigger_reasons
    assert "verifier_t1_fidelity_blindspot_expand_perturbation" in plan.trigger_reasons
    assert "verifier_t2_taste_predicate_tightening" in plan.trigger_reasons
    assert plan.next_hardness.perturbation_frac > 0.05

    # 3. Strict JSON (`allow_nan=False`) rejection of 1e308 overflow & huge-int repr bombs on all 6 engines
    engines_and_payloads = [
        (multiband_emc._compile_ns(215.0), {"materials": [10**5000] * 6, "thicknesses_nm": [1e308] * 6}),
        (photothermal_rcwa._compile_helper_ns(), {
            "top_dielectric": "TiO2", "refractory_metal": "TiN", "period_um": 0.8, "h_top_um": 0.2,
            "f1_top": 0.2, "f2_top": 0.2, "gap_top": 1e308, "h_sp1_um": 0.2, "h_mid_um": 0.04,
            "f_mid": 0.5, "shift_mid": 0.2, "h_wg_um": 0.1,
        }),
        (viscoelastic_psv._compile_ns(), {
            "materials": [10**5000] * 5, "thicknesses_mm": [1e308] * 5,
            "bondline_um": 1e308, "adhesive_grade": "rigid_epoxy",
        }),
        (architected_3d_truss._compile_ns(), {
            "material": "Ti6Al4V", "r_sc_z": 1e308, "r_sc_xy": 0.03, "r_bcc": 0.03,
            "r_oct_xy": 0.03, "r_oct_z": 0.03, "r_sub": 0.03, "oval_ratio": 1.0,
            "c_over_a": 1.0, "shift_face": 0.0, "shift_body": 0.0,
        }),
        (bistable_multimode._compile_ns(), {
            "material": "Nylon_PA12", "arch_rise_mm": 4.0, "arch_rise_ratio": 1.0,
            "arch_thick_mid_mm": 0.6, "arch_thick_end_mm": 0.5, "shape_harm2": 1e308,
            "lower_thick_ratio": 1.0, "shuttle_sep_mm": 12.0, "shuttle_thick_mm": 3.0,
            "wall_thick_mm": 5.0, "base_offset_mm": 2.0,
        }),
        (grazing_flow_acoustic._compile_ns(), {
            "open_area_frac": 1e308, "depth_mm": 35.0, "porosity_ratio": 0.05,
            "d_pores_mm": [1.0] * 4, "l_coils_mm": [80.0] * 4,
        }),
    ]
    for ns, bad_payload in engines_and_payloads:
        out = ns["verify"](bad_payload)
        assert out["passed"] is False
        json.dumps(out, allow_nan=False)
