"""Comprehensive test suite for the Open-World Hard Metamaterial Generator Pipeline."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from metron.generator.open_world import (
    ALL_PHYSICS_FAMILIES,
    BackwardHardnessSynthesizer,
    CLIBareLLMProbe,
    ConceptPrimitive,
    DifficultyTier,
    HardnessConfig,
    HeuristicBareProber,
    ObjectiveDifficultyProfile,
    OpenWorldMetamaterialFactory,
    OpenWorldTask,
    SynthesizedDraft,
    VerifierAuditReport,
    assert_method_neutral,
    audit_verifier_package,
    classify_difficulty_tier,
    export_open_world_benchmark,
    extract_json_object,
    find_jargon_violations,
    load_concepts_json,
    run_verifier_on_candidates,
    run_verifier_self_test,
    run_verifier_single,
    synthesize_from_llm_hook,
    synthesize_physics_family,
)


# ---------------------------------------------------------------------------
# Helpers for Gate Unit Tests
# ---------------------------------------------------------------------------

_SIMPLE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["x", "y"],
    "properties": {
        "x": {"type": "number", "minimum": 0.0, "maximum": 10.0},
        "y": {"type": "number", "minimum": 0.0, "maximum": 10.0},
    },
}

_GOOD_VERIFIER = """
import math

def self_test():
    # Analytical unit-circle conservation identity sin^2 + cos^2 == 1
    err = abs(math.sin(0.73) ** 2 + math.cos(0.73) ** 2 - 1.0)
    return {"passed": err < 1e-12, "err": err}

def verify(candidate):
    x = float(candidate["x"])
    y = float(candidate["y"])
    dist2 = (x - 7.3) ** 2 + (y - 2.6) ** 2
    radius2 = 0.25 ** 2
    margin = (radius2 - dist2) / radius2
    score = 10.0 - math.sqrt(dist2)
    return {
        "passed": bool(margin >= 0.0),
        "primary_score": float(score),
        "nominal_score": float(score + 0.2),
        "worst_case_score": float(score),
        "min_margin": float(margin),
        "margins": {"target_ball": float(margin)},
        "metrics": {"dist": float(math.sqrt(dist2))},
        "reasons": [] if margin >= 0.0 else ["outside target ball"],
    }
"""


# ---------------------------------------------------------------------------
# 1. Five-Gate Verifier Audit Tests (G1 - G5)
# ---------------------------------------------------------------------------


def test_audit_passes_clean_smooth_verifier() -> None:
    report = audit_verifier_package(
        _GOOD_VERIFIER,
        _SIMPLE_SCHEMA,
        {"x": 7.3, "y": 2.6},
        random_samples=64,
        seed=42,
    )
    assert report.passed is True
    assert report.g1_ast_safe is True
    assert report.g2_self_test_passed is True
    assert report.g3_witness_passed is True
    assert report.g4_trivial_rejected is True
    assert report.g5_neighborhood_smooth is True
    assert report.witness_margin >= 0.99
    assert report.random_pass_rate < 0.05


@pytest.mark.parametrize(
    "bad_source,expected_fragment",
    [
        ("import os\ndef self_test(): return True\ndef verify(c): return {'passed': False, 'primary_score': 0.0, 'min_margin': -1.0}\n", "os"),
        ("import subprocess\ndef self_test(): return True\ndef verify(c): return {'passed': False, 'primary_score': 0.0, 'min_margin': -1.0}\n", "subprocess"),
        ("import socket\ndef self_test(): return True\ndef verify(c): return {'passed': False, 'primary_score': 0.0, 'min_margin': -1.0}\n", "socket"),
        ("from urllib import request\ndef self_test(): return True\ndef verify(c): return {'passed': False, 'primary_score': 0.0, 'min_margin': -1.0}\n", "urllib"),
        ("from metron.core import digest\ndef self_test(): return True\ndef verify(c): return {'passed': False, 'primary_score': 0.0, 'min_margin': -1.0}\n", "metron"),
        ("def self_test(): return open('/etc/passwd')\ndef verify(c): return {'passed': False, 'primary_score': 0.0, 'min_margin': -1.0}\n", "open"),
        ("def self_test(): return eval('1+1') == 2\ndef verify(c): return {'passed': False, 'primary_score': 0.0, 'min_margin': -1.0}\n", "eval"),
        ("def self_test(): exec('x=1'); return True\ndef verify(c): return {'passed': False, 'primary_score': 0.0, 'min_margin': -1.0}\n", "exec"),
        ("def self_test(): return __import__('os') is not None\ndef verify(c): return {'passed': False, 'primary_score': 0.0, 'min_margin': -1.0}\n", "__import__"),
        ("def self_test(): return ().__class__.__subclasses__() is not None\ndef verify(c): return {'passed': False, 'primary_score': 0.0, 'min_margin': -1.0}\n", "__class__"),
    ],
)
def test_gate1_rejects_unsafe_ast(bad_source: str, expected_fragment: str) -> None:
    report = audit_verifier_package(bad_source, _SIMPLE_SCHEMA, {"x": 7.3, "y": 2.6}, random_samples=16)
    assert report.passed is False
    assert report.g1_ast_safe is False
    assert any(expected_fragment in r for r in report.reasons)


def test_gate2_rejects_failing_self_test() -> None:
    bad_g2 = _GOOD_VERIFIER.replace("err < 1e-12", "False")
    report = audit_verifier_package(bad_g2, _SIMPLE_SCHEMA, {"x": 7.3, "y": 2.6}, random_samples=32)
    assert report.g1_ast_safe is True
    assert report.g2_self_test_passed is False
    assert report.passed is False


def test_gate3_rejects_failing_witness() -> None:
    # Witness sits far from target ball (7.3, 2.6)
    report = audit_verifier_package(_GOOD_VERIFIER, _SIMPLE_SCHEMA, {"x": 1.0, "y": 1.0}, random_samples=32)
    assert report.g1_ast_safe is True
    assert report.g2_self_test_passed is True
    assert report.g3_witness_passed is False
    assert report.passed is False


def test_gate4_rejects_vacuous_always_pass_verifier() -> None:
    vacuous = """
def self_test():
    return {"passed": True}

def verify(candidate):
    return {
        "passed": True,
        "primary_score": 1.0,
        "min_margin": 1.0,
        "margins": {"trivial": 1.0},
        "metrics": {},
        "reasons": [],
    }
"""
    report = audit_verifier_package(vacuous, _SIMPLE_SCHEMA, {"x": 5.0, "y": 5.0}, random_samples=32)
    assert report.g1_ast_safe is True
    assert report.g2_self_test_passed is True
    assert report.g3_witness_passed is True
    assert report.g4_trivial_rejected is False
    assert report.random_pass_rate == pytest.approx(1.0)
    assert report.trivial_pass_count == report.trivial_total
    assert report.passed is False


def test_gate5_rejects_nan_and_singular_neighborhood() -> None:
    singular_nan = """
import math

def self_test():
    return True

def verify(candidate):
    x = float(candidate["x"])
    y = float(candidate["y"])
    if abs(x - 7.3) < 1e-9 and abs(y - 2.6) < 1e-9:
        return {"passed": True, "primary_score": 1.0, "min_margin": 0.5, "margins": {"ok": 0.5}, "metrics": {}}
    if abs(x - 7.3) < 0.2 and abs(y - 2.6) < 0.2:
        # Singular NaN spike in immediate +/-0.5% neighborhood!
        return {"passed": False, "primary_score": float("nan"), "min_margin": -1.0, "margins": {"ok": -1.0}, "metrics": {}}
    return {"passed": False, "primary_score": 0.0, "min_margin": -1.0, "margins": {"ok": -1.0}, "metrics": {}}
"""
    report = audit_verifier_package(singular_nan, _SIMPLE_SCHEMA, {"x": 7.3, "y": 2.6}, random_samples=32)
    assert report.g1_ast_safe is True
    assert report.g2_self_test_passed is True
    assert report.g3_witness_passed is True
    assert report.g4_trivial_rejected is True
    assert report.g5_neighborhood_smooth is False
    assert report.passed is False


# ---------------------------------------------------------------------------
# 2. All 4 Real Physics Metamaterial Families: Self-Test + 5-Gate Audit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family_id", ALL_PHYSICS_FAMILIES)
def test_all_four_physics_families_pass_self_test_and_five_gates(family_id: str) -> None:
    hc = HardnessConfig(
        hardness_level=1,
        target_tightness=0.74,
        perturbation_frac=0.05,
        n_coupled_objectives=3,
        de_cliche_seed=1,
    )
    draft = synthesize_physics_family(family_id, hardness=hc, seed=42)

    # Standalone verifier must not import metron
    assert "import metron" not in draft.verifier_source
    assert "from metron" not in draft.verifier_source
    # Problem statement & title must be strictly method-neutral
    assert find_jargon_violations(draft.problem_statement) == []
    assert find_jargon_violations(draft.title) == []

    # Real analytical/conservation self_test passes
    st_ok, st_details, st_err = run_verifier_self_test(draft.verifier_source, timeout_sec=10.0)
    assert st_ok is True, f"{family_id} self_test failed: {st_err}, details={st_details}"
    assert st_details.get("passed") is True

    # Full 5-gate verifier audit passes with strong non-triviality
    audit = audit_verifier_package(
        draft.verifier_source,
        draft.candidate_schema,
        draft.witness_solution,
        random_samples=64,
        seed=42,
        timeout_sec=12.0,
    )
    assert audit.passed is True, f"{family_id} failed audit: {audit.reasons}"
    assert audit.g1_ast_safe is True
    assert audit.g2_self_test_passed is True
    assert audit.g3_witness_passed is True
    assert audit.g4_trivial_rejected is True
    assert audit.g5_neighborhood_smooth is True
    assert audit.witness_margin >= 0.0
    assert audit.random_pass_rate < 0.05


def test_external_llm_synthesizer_hook_audit_integration() -> None:
    def custom_hook(
        concepts: tuple[ConceptPrimitive, ...],
        hardness: HardnessConfig,
        seed: int,
    ) -> SynthesizedDraft:
        return SynthesizedDraft(
            family_id="custom_metamaterial_hook",
            subdomain="multiphysics_coupled",
            title="Custom Dual-Resonance Metamaterial Cavity",
            concept_tags=("custom_hook",),
            literature_anchors=("Custom Ref (2026)",),
            problem_statement=(
                "Design a dual-resonance metamaterial cavity choosing continuous normalized "
                "geometry parameters x and y in [0, 10] to achieve target impedance matching "
                "within radius 0.25 of (7.3, 2.6)."
            ),
            candidate_schema=_SIMPLE_SCHEMA,
            verifier_source=_GOOD_VERIFIER,
            witness_solution={"x": 7.3, "y": 2.6},
            witness_metrics={"score": 10.0},
            hardness=hardness,
        )

    draft, audit, w_report = synthesize_from_llm_hook(
        custom_hook,
        concepts=(),
        hardness=HardnessConfig(),
        seed=7,
        audit_random_samples=32,
    )
    assert draft.family_id == "custom_metamaterial_hook"
    assert audit.passed is True
    assert w_report["passed"] is True


# ---------------------------------------------------------------------------
# 3. Iterative Hardness Escalation Loop & Objective Tier Classification
# ---------------------------------------------------------------------------


def test_tier_classifier_monotonic_boundaries() -> None:
    t4 = ObjectiveDifficultyProfile(
        bare_llm_pass_at_k=0.0,
        bare_llm_shots=4,
        random_pass_rate=0.0,
        simple_opt_gap=0.25,
        perturbation_drop_rel=0.08,
    )
    t3 = ObjectiveDifficultyProfile(
        bare_llm_pass_at_k=0.10,
        bare_llm_shots=10,
        random_pass_rate=0.0,
        simple_opt_gap=0.10,
        perturbation_drop_rel=0.05,
    )
    t2 = ObjectiveDifficultyProfile(
        bare_llm_pass_at_k=0.25,
        bare_llm_shots=4,
        random_pass_rate=0.02,
        simple_opt_gap=0.0,
        perturbation_drop_rel=0.04,
    )
    t1 = ObjectiveDifficultyProfile(
        bare_llm_pass_at_k=0.75,
        bare_llm_shots=4,
        random_pass_rate=0.08,
        simple_opt_gap=0.0,
        perturbation_drop_rel=0.02,
    )
    assert classify_difficulty_tier(t4) == DifficultyTier.T4_FRONTIER
    assert classify_difficulty_tier(t3) == DifficultyTier.T3_HARD
    assert classify_difficulty_tier(t2) == DifficultyTier.T2_INTERMEDIATE
    assert classify_difficulty_tier(t1) == DifficultyTier.T1_FOUNDATION


def test_iterative_hardness_escalation_stumps_mock_bare_llm() -> None:
    """Round-0 loose draft is solved by a mock bare LLM -> escalator tightens physics targets
    and fabrication perturbation -> Round 1/2 stumps bare LLM to 0% while witness still passes 5 gates!
    """
    loose_initial = HardnessConfig(
        hardness_level=1,
        target_tightness=0.18,
        perturbation_frac=0.02,
        n_coupled_objectives=2,
        de_cliche_seed=3,
    )

    # Pre-synthesize a suboptimal physical guess that passes loose Round-0 targets
    # (simulating a strong bare LLM producing an approximate textbook laminate design).
    round0_preview = synthesize_physics_family("phononic_bandgap_1d", hardness=loose_initial, seed=100)
    suboptimal_guess = copy.deepcopy(round0_preview.witness_solution)
    # Shift thicknesses 14% toward the bounds midpoint (4.55 mm) — strictly in-bounds and genuinely
    # suboptimal: clears loose Round-0 targets (tightness=0.18, eps=2%), but fails tight escalated targets!
    suboptimal_guess["thicknesses_mm"] = [
        round(min(8.5, max(0.6, 0.86 * d + 0.14 * 4.55)), 4)
        for d in suboptimal_guess["thicknesses_mm"]
    ]
    r0_check = run_verifier_single(round0_preview.verifier_source, suboptimal_guess)
    assert r0_check["passed"] is True, f"Precondition failed: {r0_check}"

    class MockBareLLMProbe:
        backend_name = "mock_bare_llm"

        def probe(
            self,
            problem_statement: str,
            candidate_schema: dict[str, Any],
            verifier_source: str,
            *,
            shots: int = 4,
            seed: int = 42,
        ) -> tuple[float, int, dict[str, Any]]:
            # Always proposes its fixed textbook approximation (plus small shot variations)
            candidates = []
            for s in range(shots):
                cand = copy.deepcopy(suboptimal_guess)
                scale = 1.0 + 0.015 * (s - 1)
                cand["thicknesses_mm"] = [
                    round(min(8.5, max(0.6, d * scale)), 4) for d in cand["thicknesses_mm"]
                ]
                candidates.append(cand)
            evals = run_verifier_on_candidates(verifier_source, candidates, timeout_sec=10.0)
            n_pass = sum(1 for e in evals if e["ok"] and e["passed"])
            return n_pass / float(shots), shots, {"passed_shots": n_pass}

    synth = BackwardHardnessSynthesizer(
        bare_probe=MockBareLLMProbe(),
        target_tier=DifficultyTier.T4_FRONTIER,
        max_rounds=3,
        bare_shots=4,
        audit_random_samples=32,
        local_opt_budget=16,
    )
    result = synth.synthesize(
        "phononic_bandgap_1d",
        task_id="owm_esc_test_001",
        seed=100,
        initial_hardness=loose_initial,
    )

    assert result.succeeded is True
    assert result.task is not None
    # Verify Round-0 was solved by bare LLM, triggering escalation!
    assert len(result.rounds) >= 2
    assert result.rounds[0].audit_passed is True
    assert result.rounds[0].bare_llm_pass_at_k is not None
    assert result.rounds[0].bare_llm_pass_at_k > 0.0
    assert result.rounds[0].action == "escalate_hardness"

    # Verify escalation increased tightness & perturbation and stumped bare LLM to 0%
    assert result.rounds[-1].hardness.target_tightness > result.rounds[0].hardness.target_tightness
    assert result.rounds[-1].hardness.perturbation_frac > result.rounds[0].hardness.perturbation_frac
    assert result.task.difficulty_profile.bare_llm_pass_at_k == 0.0
    assert result.task.difficulty_profile.escalation_rounds >= 1
    # Witness solution STILL passes all 5 audit gates!
    assert result.task.audit_report.passed is True
    assert result.task.audit_report.g3_witness_passed is True
    assert result.task.tier in (DifficultyTier.T3_HARD, DifficultyTier.T4_FRONTIER)


# ---------------------------------------------------------------------------
# 4. Bare LLM CLI Probe & JSON Extraction
# ---------------------------------------------------------------------------


def test_extract_json_object_and_cli_bare_probe() -> None:
    assert extract_json_object('{"x": 1.0, "y": 2.0}') == {"x": 1.0, "y": 2.0}
    fenced = 'Physics analysis...\n```json\n{"x": 7.3, "y": 2.6}\n```\nDone.'
    assert extract_json_object(fenced) == {"x": 7.3, "y": 2.6}
    prose = 'First try {"bad": } then final answer: {"x": 7.3, "y": 2.6} thanks.'
    assert extract_json_object(prose) == {"x": 7.3, "y": 2.6}

    # Test CLIBareLLMProbe using an inline Python command simulating a bare CLI LLM
    mock_cli = CLIBareLLMProbe(
        command_template=[
            sys.executable,
            "-c",
            'import sys; _ = sys.stdin.read(); print("```json\\n{\\"x\\": 7.3, \\"y\\": 2.6}\\n```")',
        ],
        backend_name="mock_cli_llm",
        timeout_sec=10.0,
    )
    pass_rate, shots, details = mock_cli.probe(
        "Find (x, y) near (7.3, 2.6).",
        _SIMPLE_SCHEMA,
        _GOOD_VERIFIER,
        shots=2,
    )
    assert shots == 2
    assert pass_rate == pytest.approx(1.0)
    assert details["parsed_shots"] == 2
    assert details["passed_shots"] == 2


# ---------------------------------------------------------------------------
# 5. Method-Neutrality & Public / Sealed-Witness Split Export (Factory E2E)
# ---------------------------------------------------------------------------


def test_method_neutrality_enforcement_and_scientific_false_positive_safety() -> None:
    # Genuine scientific terms must NOT trigger jargon filter
    assert_method_neutral(
        "Optimize safety factor, optical refractor index, chemical reactor wall, and fabrication metrology."
    )

    # Internal Metron jargon MUST raise ValueError
    for bad_term in ("CORE_F0", "Metron", "Actor", "Zone C", "DomainPack"):
        with pytest.raises(ValueError, match="Method-neutrality violation"):
            assert_method_neutral(f"Design a metamaterial evaluated by {bad_term}.")

    # OpenWorldTask constructor itself blocks jargon
    dummy_audit = VerifierAuditReport(
        g1_ast_safe=True,
        g2_self_test_passed=True,
        g3_witness_passed=True,
        g4_trivial_rejected=True,
        g5_neighborhood_smooth=True,
        random_pass_rate=0.0,
        witness_margin=0.1,
    )
    dummy_prof = ObjectiveDifficultyProfile(
        bare_llm_pass_at_k=0.0,
        bare_llm_shots=4,
        random_pass_rate=0.0,
        simple_opt_gap=0.2,
        perturbation_drop_rel=0.05,
    )
    with pytest.raises(ValueError, match="Method-neutrality violation"):
        OpenWorldTask(
            task_id="bad_001",
            title="Clean Title",
            subdomain="acoustic_phononic",
            concept_tags=(),
            literature_anchors=(),
            problem_statement="Use Metron Actor under Zone C CORE_F0 constraints.",
            candidate_schema=_SIMPLE_SCHEMA,
            verifier_source=_GOOD_VERIFIER,
            witness_solution={"x": 7.3, "y": 2.6},
            witness_report={"passed": True},
            audit_report=dummy_audit,
            difficulty_profile=dummy_prof,
            tier=DifficultyTier.T4_FRONTIER,
        )


def test_factory_end_to_end_external_concepts_and_split_export(tmp_path: Path) -> None:
    # Write an external concepts.json file to test open-world literature concept ingestion
    concepts_path = tmp_path / "external_concepts.json"
    concepts_payload = {
        "concepts": [
            {
                "concept_id": "topo_chirality_2026",
                "subdomain": "mechanical_architected",
                "name": "Chiral-Reinforced Auxetic Rib Coupling",
                "physics_principles": ["Timoshenko beam shear-flexural coupling"],
                "competing_objectives": ["Negative Poisson ratio vs compressive buckling"],
                "fabrication_realities": ["+/-7% laser powder-bed fusion strut erosion"],
                "literature_ref": "Open-World Metamaterials Survey (2026)",
                "tags": ["chiral_auxetic"],
            }
        ]
    }
    concepts_path.write_text(json.dumps(concepts_payload), encoding="utf-8")
    loaded = load_concepts_json(concepts_path)
    assert len(loaded) == 1
    assert loaded[0].concept_id == "topo_chirality_2026"

    factory = OpenWorldMetamaterialFactory(
        concepts_json_path=concepts_path,
        bare_probe=HeuristicBareProber(),
        target_tier=DifficultyTier.T4_FRONTIER,
        max_rounds=2,
        bare_shots=4,
        audit_random_samples=32,
        local_opt_budget=14,
        seed=42,
    )
    export_dir = tmp_path / "exported_bench"
    bench = factory.generate_benchmark(
        num_tasks=4,
        families=list(ALL_PHYSICS_FAMILIES),
        output_dir=export_dir,
    )

    assert bench.total_tasks == 4
    assert len({t.task_digest for t in bench.tasks}) == 4
    assert len({t.metadata["family_id"] for t in bench.tasks}) == 4
    assert all(t.audit_report.passed for t in bench.tasks)

    # Verify split export files exist
    pub_path = export_dir / "benchmark.json"
    sealed_path = export_dir / "sealed_witnesses.json"
    summary_path = export_dir / "summary.md"
    assert pub_path.is_file()
    assert sealed_path.is_file()
    assert summary_path.is_file()

    # Strict anti-leakage verification: public benchmark.json MUST NOT contain `witness_solution` anywhere!
    pub_raw = pub_path.read_text(encoding="utf-8")
    assert "witness_solution" not in pub_raw
    pub_data = json.loads(pub_raw)
    assert pub_data["total_tasks"] == 4
    assert pub_data["benchmark_digest"] == bench.benchmark_digest

    # Verify zero internal jargon in exported public tasks
    for task_dict in pub_data["tasks"]:
        assert "witness_solution" not in task_dict
        assert find_jargon_violations(task_dict["problem_statement"]) == []
        assert find_jargon_violations(task_dict["title"]) == []

    # Verify sealed_witnesses.json holds valid existence proofs that pass public verify.py 100%
    sealed_data = json.loads(sealed_path.read_text(encoding="utf-8"))
    assert sealed_data["total_witnesses"] == 4
    for task_dict in pub_data["tasks"]:
        tid = task_dict["task_id"]
        w_entry = sealed_data["witnesses"][tid]
        assert w_entry["task_digest"] == task_dict["task_digest"]
        eval_res = run_verifier_single(
            task_dict["verifier_source"],
            w_entry["witness_solution"],
            timeout_sec=10.0,
        )
        assert eval_res["ok"] is True
        assert eval_res["passed"] is True
        assert eval_res["min_margin"] >= 0.0

    # Verify human-readable Markdown summary
    summary_md = summary_path.read_text(encoding="utf-8")
    assert bench.benchmark_digest in summary_md
    assert "witness_solution" not in summary_md
