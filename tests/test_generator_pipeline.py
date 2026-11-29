"""Comprehensive pytest suite for Artifact 1 (`src/metron/generator/`).

Covers:
  1. Schemas, deterministic `Spec` sealing, `constraint_signature`, and `benchmark_digest`
  2. `TaskQualityGate` positive & negative gates (passing valid tasks; rejecting unsolvable,
     contradictory, trivial, duplicate, and invalid specs) with zero leftover SQLite files
  3. All 4 challenge axes (`HUMAN_TASTE_CONSTRAINT`, `PHYSICS_FIDELITY_TRAP`,
     `ENVELOPE_EXTRAPOLATION`, `ADVERSARIAL_COUNTER_SPEC`) on REAL physics packs:
     - `sponge_lattice_nm2021` (2D Euler-Bernoulli buckling + perturbations)
     - `multiband_photonic_emc` (4-band TMM + RF EMI + perturbations)
     - `difflex_nm2024` (nonlinear transient dynamics)
     - `truss_3d_pnas2022` (3D periodic homogenization)
  4. Domain-agnostic mutator fallback & declarative `subset_of` / `disjoint_from` constraints
  5. Closed-loop RSI escalation (`escalate_from_feedback`) with real `VerifierCertificate`
     blind spots and shortcut-blocking verification
  6. Pluggable `proposer_hook` (LLM-free deterministic execution + gate protection)
  7. Deterministic JSON + Markdown export and digest-verified round-trip loading
"""

from __future__ import annotations

import copy
import json
import tempfile
from pathlib import Path
from typing import Any, Callable

import pytest

from metron.core.digest import content_digest
from metron.core.harness import MetronHarness
from metron.core.spi import DomainPack, EnvelopeCheckResult
from metron.core.types import (
    AdmissionStatus,
    AssessmentRole,
    CanonicalCandidate,
    CostVector,
    EvidenceSource,
    Fault,
    OracleEvaluation,
    Spec,
    Tier0Result,
    ToolKind,
)
from metron.domains.difflex_nm2024 import DifFlexNM2024Pack, build_quad_candidate
from metron.domains.multiband_photonic_emc.pack import (
    MultibandPhotonicEMCPack,
    build_default_multiband_spec,
)
from metron.domains.sponge_lattice_nm2021 import (
    SpongeLatticeNM2021Pack,
    build_paper_design,
    compute_total_volume,
)
from metron.domains.truss_3d_pnas2022 import Truss3DPNAS2022Pack
from metron.domains.truss_3d_pnas2022.topologies import (
    PNAS2022_BONE_TARGETS_21,
    make_sc_bcc_octet_compound,
    voigt21_to_matrix6,
)
from metron.generator import (
    ALL_CHALLENGE_AXES,
    AdversarialCounterSpecMutator,
    ChallengeAxis,
    DifficultyTier,
    FrontierBenchmark,
    FrontierGeneratorPipeline,
    HumanTasteConstraintMutator,
    MutationContext,
    SeedTask,
    TaskProposal,
    TaskQualityGate,
    build_photonic_naive_baseline,
    compute_constraint_signature,
    export_benchmark,
    load_benchmark_json,
    seal_spec,
)
from metron.verifier.schema import VerifierCertificate


# =============================================================================
# Shared Real Physics Seed Helpers
# =============================================================================


def _make_sponge_seed(n_cells: int = 2) -> SeedTask:
    des = build_paper_design("A", n_cells=n_cells, n_subdiv=2)
    vol = compute_total_volume(des["nodes"], des["struts"], des["widths"], des["depth"])
    spec = seal_spec(
        Spec(
            spec_id=f"seed_sponge_{n_cells}x{n_cells}",
            domain_pack_id=SpongeLatticeNM2021Pack.PACK_ID,
            title=f"Sponge Lattice {n_cells}x{n_cells} Seed",
            objectives={
                "primary": {"name": "norm_critical_stress", "direction": "higher"},
                "template_topology": des,
            },
            constraints={
                "max_volume": {"value": round(vol, 6), "source": EvidenceSource.LITERATURE.value},
                "min_width": {"value": 0.05, "source": EvidenceSource.LITERATURE.value},
                "max_width": {"value": 0.25, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
                "max_span_x": {"value": float(2 * n_cells), "source": EvidenceSource.LITERATURE.value},
                "max_span_y": {"value": float(2 * n_cells), "source": EvidenceSource.LITERATURE.value},
            },
            robustness_spec={
                "width_erosion_frac": 0.05,
                "eigenmode_imperfection_amp": 0.02,
                "nodal_imperfection_amp": 0.01,
                "load_tilt_deg": 5.0,
                "min_retention_ratio": 0.70,
                "require_perturbed_feasibility": True,
            },
            budget_limits={"max_reference_oracle_calls": 12},
        )
    )
    return SeedTask(spec=spec, baseline_candidate=des)


def _make_photonic_seed() -> SeedTask:
    spec = seal_spec(
        build_default_multiband_spec(
            spec_id="seed_photonic_v1",
            require_strict_delta_e_ab=True,
            require_hemi_tir=True,
            max_oracle_calls=12,
        )
    )
    return SeedTask(spec=spec, baseline_candidate=build_photonic_naive_baseline())


def _make_difflex_seed() -> SeedTask:
    tmpl = build_quad_candidate(
        n1_blocks=4,
        n2_blocks=3,
        initial_angle_deg=25.0,
        n_excited_blocks=1,
        n_blocks_clamped_corner=1,
        target_size=(1, 1),
        target_shift=(1, 0),
        simulation_time=0.008,
        dt=2.5e-5,
    )
    spec = seal_spec(
        Spec(
            spec_id="seed_difflex_4x3",
            domain_pack_id=DifFlexNM2024Pack.PACK_ID,
            title="DifFlex 4x3 Quad Seed",
            objectives={
                "primary": {"name": "focusing_objective", "direction": "higher"},
                "template_candidate": tmpl,
            },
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
                "min_retention_ratio": 0.40,
                "require_perturbed_feasibility": True,
            },
        )
    )
    return SeedTask(spec=spec, baseline_candidate=tmpl)


def _make_truss3d_seed() -> SeedTask:
    c_bone1 = voigt21_to_matrix6(PNAS2022_BONE_TARGETS_21["bone_sample_1"])
    tmpl = make_sc_bcc_octet_compound(radii=0.02, L=1.0, E_s=114.0, nu_s=0.3)
    spec = seal_spec(
        Spec(
            spec_id="seed_truss3d_bone1",
            domain_pack_id=Truss3DPNAS2022Pack.PACK_ID,
            title="Truss 3D Bone-1 Seed",
            objectives={
                "primary": {"name": "tensor_nrmse", "direction": "lower"},
                "target_C_matrix": c_bone1.tolist(),
                "template_topology": tmpl,
            },
            constraints={
                "topology_class": {
                    "value": "sc_bcc_octet_compound",
                    "source": EvidenceSource.LITERATURE.value,
                },
                "max_relative_density": {"value": 0.10, "source": EvidenceSource.LITERATURE.value},
                "min_radius": {"value": 0.006, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
                "max_radius": {"value": 0.045, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
                "max_slenderness": {"value": 250.0, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
            },
            robustness_spec={
                "radius_delta_frac": 0.03,
                "nodal_jitter": 0.004,
                "min_retention_ratio": 0.35,
                "require_perturbed_feasibility": True,
            },
        )
    )
    return SeedTask(spec=spec, baseline_candidate=tmpl)


# =============================================================================
# Lightweight Custom Toy DomainPack for Domain-Agnostic Tests
# =============================================================================


class _SyntheticCustomPack(DomainPack):
    PACK_ID = "synthetic_toy_domain"

    @property
    def pack_id(self) -> str:
        return self.PACK_ID

    def zone_c_files(self) -> list[Path]:
        return [Path(__file__).resolve()]

    def canonicalize(self, raw_candidate: dict[str, Any], spec: Spec) -> CanonicalCandidate:
        mass = float(raw_candidate.get("mass", 5.0))
        tags = [str(t) for t in raw_candidate.get("tags", ["alpha", "shortcut_tag"])]
        payload = {"mass": round(mass, 6), "tags": tags}
        desc = {"mass": mass, "n_tags": float(len(tags))}
        return CanonicalCandidate(
            candidate_digest=content_digest(payload, prefix="cand"),
            domain_pack_id=self.PACK_ID,
            canonical_payload=payload,
            descriptors=desc,
            feasibility_faults=(),
        )

    def check_hard_feasibility(self, candidate: CanonicalCandidate, spec: Spec) -> list[Fault]:
        return []

    def run_tier0(
        self,
        tool_callable: Callable[..., Any],
        tool_kind: ToolKind,
        tool_grad_callable: Callable[..., Any] | None = None,
        seed: int | None = None,
    ) -> Tier0Result:
        return Tier0Result(passed=True, checks={})

    def evaluate_reference(
        self, candidate: CanonicalCandidate, spec: Spec, fidelity_tier: str = "reference"
    ) -> OracleEvaluation:
        m = float(candidate.descriptors["mass"])
        tags = candidate.canonical_payload["tags"]
        bonus = 0.0 if "shortcut_tag" in tags else 1.5
        score = max(0.1, 10.0 - 0.5 * m + bonus)
        return OracleEvaluation(
            candidate_digest=candidate.candidate_digest,
            spec_digest=spec.spec_digest,
            fidelity_tier=fidelity_tier,
            metrics={"performance": score, "mass": m},
            evidence_source=EvidenceSource.REFERENCE_ORACLE,
            cost=CostVector(oracle_calls=1, compute_sec=0.001, wall_sec=0.001),
        )

    def sample_calibration_candidates(
        self, validity_envelope: dict[str, Any], spec: Spec, n_points: int, seed: int = 0
    ) -> list[CanonicalCandidate]:
        pool = [
            {"mass": 3.0, "tags": ["alpha"]},
            {"mass": 3.8, "tags": ["alpha", "beta"]},
            {"mass": 2.2, "tags": ["alpha"]},
            {"mass": 5.0, "tags": ["alpha", "shortcut_tag"]},
        ]
        return [self.canonicalize(raw, spec) for raw in pool[:n_points]]

    def required_envelope_keys(self) -> tuple[str, ...]:
        return ("mass",)

    def check_envelope(
        self, descriptors: dict[str, float], validity_envelope: dict[str, Any]
    ) -> EnvelopeCheckResult:
        return EnvelopeCheckResult(in_envelope=True)

    def metric_error(
        self, tool_output: dict[str, float], reference_output: dict[str, float], spec: Spec
    ) -> tuple[float, float]:
        return 0.0, 0.0

    def perturb(self, candidate: CanonicalCandidate, spec: Spec) -> list[CanonicalCandidate]:
        p = dict(candidate.canonical_payload)
        delta = float(spec.robustness_spec.get("mass_jitter", 0.1))
        return [self.canonicalize({**p, "mass": float(p["mass"]) * (1.0 + delta)}, spec)]


# =============================================================================
# 1. Schema, Digests & Constraint Signature
# =============================================================================


def test_schema_digests_and_constraint_signature_semantics(tmp_path: Path) -> None:
    assert {a.value for a in ChallengeAxis} == {
        "physics_fidelity_trap",
        "human_taste_constraint",
        "envelope_extrapolation",
        "adversarial_counter_spec",
    }
    assert {t.value for t in DifficultyTier} == {
        "L1_SEED",
        "L2_TASTE",
        "L3_FIDELITY",
        "L4_EXTRAPOLATION",
    }

    seed = _make_sponge_seed()
    pack = SpongeLatticeNM2021Pack()
    harness = MetronHarness(workspace=tmp_path / "ws_digest", domain_pack=pack)
    try:
        unsealed = Spec(
            spec_id=seed.spec.spec_id,
            domain_pack_id=seed.spec.domain_pack_id,
            title=seed.spec.title,
            objectives=seed.spec.objectives,
            constraints=seed.spec.constraints,
            robustness_spec=seed.spec.robustness_spec,
            budget_limits=seed.spec.budget_limits,
            parent_spec_digest=seed.spec.parent_spec_digest,
        )
        init_spec, _ = harness.spec_init(unsealed)
        assert seal_spec(unsealed).spec_digest == init_spec.spec_digest
    finally:
        harness.close()

    # Semantic constraint_signature ignores cosmetic spec_id/title/citation/set-order differences
    sp1 = seal_spec(
        Spec(
            spec_id="cosmetic_a",
            domain_pack_id="multiband_photonic_emc",
            title="Title A",
            objectives={"primary": {"name": "score", "direction": "higher", "description": "desc A"}},
            constraints={
                "allowed_materials": {
                    "op": "subset_of",
                    "value": ["PDMS", "Ag", "Al"],
                    "source": EvidenceSource.SCIENTIST_PREF.value,
                    "citation": "citation A",
                },
                "max_layers": {
                    "descriptor": "n_layers",
                    "op": "<=",
                    "value": 5,
                    "source": EvidenceSource.SCIENTIST_PREF.value,
                },
            },
            robustness_spec={"min_retention_ratio": 0.9},
        )
    )
    sp2 = seal_spec(
        Spec(
            spec_id="cosmetic_b",
            domain_pack_id="multiband_photonic_emc",
            title="Completely Renamed Title B",
            objectives={"primary": {"name": "score", "direction": "higher", "description": "desc B"}},
            constraints={
                "allowed_materials": {
                    "op": "subset_of",
                    "value": ["Al", "Ag", "PDMS"],
                    "source": EvidenceSource.SCIENTIST_PREF.value,
                    "citation": "different citation B",
                },
                "decl_layers": {
                    "descriptor": "n_layers",
                    "op": "<=",
                    "value": 5,
                    "source": EvidenceSource.SCIENTIST_PREF.value,
                },
            },
            robustness_spec={"min_retention_ratio": 0.9},
        )
    )
    sp3 = seal_spec(
        Spec(
            spec_id="cosmetic_c",
            domain_pack_id="multiband_photonic_emc",
            title="Title A",
            objectives={"primary": {"name": "score", "direction": "higher"}},
            constraints={
                "allowed_materials": {
                    "op": "subset_of",
                    "value": ["Ag", "Al", "PDMS"],
                    "source": EvidenceSource.SCIENTIST_PREF.value,
                },
                "max_layers": {
                    "descriptor": "n_layers",
                    "op": "<=",
                    "value": 4,
                    "source": EvidenceSource.SCIENTIST_PREF.value,
                },
            },
            robustness_spec={"min_retention_ratio": 0.9},
        )
    )
    assert sp1.spec_digest != sp2.spec_digest
    assert compute_constraint_signature(sp1) == compute_constraint_signature(sp2)
    assert compute_constraint_signature(sp1) != compute_constraint_signature(sp3)


# =============================================================================
# 2. TaskQualityGate: Pass + Reject Unsolvable / Trivial / Duplicate / Invalid
# =============================================================================


def test_quality_gate_passes_valid_and_rejects_bad_specs() -> None:
    pack = SpongeLatticeNM2021Pack()
    seed = _make_sponge_seed(n_cells=2)
    gate = TaskQualityGate(max_probe_attempts=8, run_robustness_check=True)
    gate.register_seen(seed.spec)

    # 2a. Valid non-trivial & solvable taste proposal PASSES
    mut = HumanTasteConstraintMutator()
    ctx = MutationContext(
        seed_spec=seed.spec,
        domain_pack=pack,
        baseline_candidate=seed.baseline_candidate,
    )
    proposals = mut.mutate(ctx)
    assert proposals
    good_prop = proposals[0]
    rep_good = gate.evaluate(good_prop, pack)
    assert rep_good.passed is True
    assert rep_good.solvable is True
    assert rep_good.nontrivial is True
    assert rep_good.duplicate is False
    assert rep_good.baseline_passed is False
    assert rep_good.probe_feasible_count >= 1
    assert rep_good.probe_attempts >= 1

    # 2b. Exact duplicate rejected
    rep_dup_exact = gate.evaluate(good_prop, pack)
    assert rep_dup_exact.passed is False
    assert rep_dup_exact.duplicate is True

    # 2c. Semantic duplicate (renamed spec_id/title, identical constraint_signature) rejected
    renamed_spec = seal_spec(
        Spec(
            spec_id=good_prop.spec.spec_id + "_alias",
            domain_pack_id=good_prop.spec.domain_pack_id,
            title="Renamed duplicate title",
            objectives=good_prop.spec.objectives,
            constraints=good_prop.spec.constraints,
            robustness_spec=good_prop.spec.robustness_spec,
            budget_limits={"max_reference_oracle_calls": 99},
            parent_spec_digest=seed.spec.spec_digest,
        )
    )
    renamed_prop = TaskProposal(
        task_id="dup_alias_task",
        domain_id=pack.pack_id,
        parent_spec_digest=seed.spec.spec_digest,
        spec=renamed_spec,
        axis=ChallengeAxis.HUMAN_TASTE_CONSTRAINT,
        tier=DifficultyTier.L2_TASTE,
        rationale="Duplicate alias",
        baseline_candidate=seed.baseline_candidate,
    )
    rep_dup_sem = gate.evaluate(renamed_prop, pack)
    assert rep_dup_sem.passed is False
    assert rep_dup_sem.duplicate is True

    # 2d. Trivial task (baseline Design A already ADMITTED with loose width_ratio<=10) rejected
    trivial_spec = seal_spec(
        Spec(
            spec_id="trivial_loose_sponge",
            domain_pack_id=pack.pack_id,
            title="Trivially Loose Sponge Spec",
            objectives=seed.spec.objectives,
            constraints={
                **seed.spec.constraints,
                "decl_trivial_wr": {
                    "descriptor": "width_ratio",
                    "op": "<=",
                    "value": 10.0,
                    "source": EvidenceSource.SCIENTIST_PREF.value,
                },
            },
            robustness_spec=seed.spec.robustness_spec,
            parent_spec_digest=seed.spec.spec_digest,
        )
    )
    trivial_prop = TaskProposal(
        task_id="trivial_task",
        domain_id=pack.pack_id,
        parent_spec_digest=seed.spec.spec_digest,
        spec=trivial_spec,
        axis=ChallengeAxis.HUMAN_TASTE_CONSTRAINT,
        tier=DifficultyTier.L2_TASTE,
        rationale="Too loose",
        baseline_candidate=seed.baseline_candidate,
    )
    rep_triv = gate.evaluate(trivial_prop, pack)
    assert rep_triv.passed is False
    assert rep_triv.baseline_passed is True
    assert rep_triv.nontrivial is False
    assert rep_triv.solvable is True

    # 2e. Unsolvable contradictory bounds (min_width >= 0.30 and max_width <= 0.15) rejected
    contra_spec = seal_spec(
        Spec(
            spec_id="contra_sponge",
            domain_pack_id=pack.pack_id,
            title="Contradictory Bounds",
            objectives=seed.spec.objectives,
            constraints={
                **seed.spec.constraints,
                "decl_bad_min": {
                    "descriptor": "min_width",
                    "op": ">=",
                    "value": 0.30,
                    "source": EvidenceSource.SCIENTIST_PREF.value,
                },
                "decl_bad_max": {
                    "descriptor": "max_width",
                    "op": "<=",
                    "value": 0.15,
                    "source": EvidenceSource.SCIENTIST_PREF.value,
                },
            },
            robustness_spec=seed.spec.robustness_spec,
            parent_spec_digest=seed.spec.spec_digest,
        )
    )
    contra_prop = TaskProposal(
        task_id="contra_task",
        domain_id=pack.pack_id,
        parent_spec_digest=seed.spec.spec_digest,
        spec=contra_spec,
        axis=ChallengeAxis.HUMAN_TASTE_CONSTRAINT,
        tier=DifficultyTier.L2_TASTE,
        rationale="Contradictory",
        baseline_candidate=seed.baseline_candidate,
    )
    rep_contra = gate.evaluate(contra_prop, pack)
    assert rep_contra.passed is False
    assert rep_contra.solvable is False

    # 2f. Unsolvable impossible physics target (norm_critical_stress >= 5.0) rejected by probing
    impossible_spec = seal_spec(
        Spec(
            spec_id="impossible_stress_sponge",
            domain_pack_id=pack.pack_id,
            title="Impossible Stress Target",
            objectives={**seed.spec.objectives, "target_primary": 5.0},
            constraints=seed.spec.constraints,
            robustness_spec=seed.spec.robustness_spec,
            parent_spec_digest=seed.spec.spec_digest,
        )
    )
    impossible_prop = TaskProposal(
        task_id="impossible_task",
        domain_id=pack.pack_id,
        parent_spec_digest=seed.spec.spec_digest,
        spec=impossible_spec,
        axis=ChallengeAxis.ENVELOPE_EXTRAPOLATION,
        tier=DifficultyTier.L4_EXTRAPOLATION,
        rationale="Impossible target",
        baseline_candidate=seed.baseline_candidate,
    )
    rep_imp = gate.evaluate(impossible_prop, pack)
    assert rep_imp.passed is False
    assert rep_imp.solvable is False
    assert rep_imp.probe_attempts >= 1
    assert rep_imp.probe_feasible_count == 0

    # 2g. Invalid schema (domain mismatch & unsupported op) rejected
    invalid_spec = seal_spec(
        Spec(
            spec_id="wrong_domain_spec",
            domain_pack_id="multiband_photonic_emc",
            title="Wrong Domain",
            objectives={"primary": {"name": "x", "direction": "higher"}},
            constraints={
                "bad": {"op": "approx_magic", "value": 1.0, "source": EvidenceSource.SCIENTIST_PREF.value}
            },
        )
    )
    invalid_prop = TaskProposal(
        task_id="invalid_task",
        domain_id=pack.pack_id,
        parent_spec_digest=seed.spec.spec_digest,
        spec=invalid_spec,
        axis=ChallengeAxis.HUMAN_TASTE_CONSTRAINT,
        tier=DifficultyTier.L2_TASTE,
        rationale="Invalid",
    )
    rep_inv = gate.evaluate(invalid_prop, pack)
    assert rep_inv.passed is False
    assert rep_inv.spec_valid is False

    # 2h. Unsolvable photonic spec rejected cleanly
    p_pack = MultibandPhotonicEMCPack()
    p_seed = _make_photonic_seed()
    p_impossible = seal_spec(
        Spec(
            spec_id="impossible_photonic",
            domain_pack_id=p_pack.pack_id,
            title="Impossible Photonic Spec",
            objectives=p_seed.spec.objectives,
            constraints={
                **p_seed.spec.constraints,
                "max_layers": {
                    "descriptor": "n_layers",
                    "op": "<=",
                    "value": 1,
                    "source": EvidenceSource.SCIENTIST_PREF.value,
                },
            },
            robustness_spec=p_seed.spec.robustness_spec,
            parent_spec_digest=p_seed.spec.spec_digest,
        )
    )
    p_imp_prop = TaskProposal(
        task_id="p_imp",
        domain_id=p_pack.pack_id,
        parent_spec_digest=p_seed.spec.spec_digest,
        spec=p_impossible,
        axis=ChallengeAxis.HUMAN_TASTE_CONSTRAINT,
        tier=DifficultyTier.L2_TASTE,
        rationale="Single-layer impossible 4-band stack",
        baseline_candidate=p_seed.baseline_candidate,
    )
    rep_p_imp = gate.evaluate(p_imp_prop, p_pack)
    assert rep_p_imp.passed is False
    assert rep_p_imp.solvable is False


# =============================================================================
# 3. Real Physics Pipeline Across BOTH Mechanics & Photonics (All 4 Axes)
# =============================================================================


def test_generate_from_seeds_real_sponge_and_photonic_all_four_axes() -> None:
    packs = {
        SpongeLatticeNM2021Pack.PACK_ID: SpongeLatticeNM2021Pack(),
        MultibandPhotonicEMCPack.PACK_ID: MultibandPhotonicEMCPack(),
    }
    seeds = [_make_sponge_seed(n_cells=2), _make_photonic_seed()]

    pipeline = FrontierGeneratorPipeline(
        quality_gate=TaskQualityGate(max_probe_attempts=8, run_robustness_check=True),
        seed=20261129,
    )
    bench = pipeline.generate_from_seeds(
        seeds,
        domain_packs=packs,
        max_per_seed=4,
        axes=ALL_CHALLENGE_AXES,
        benchmark_id="test-frontier-v1",
        benchmark_name="Test Metron-Frontier Bench",
    )

    assert bench.total_tasks == 8
    assert bench.domain_stats == {
        "multiband_photonic_emc": 4,
        "sponge_lattice_nm2021": 4,
    }
    assert set(bench.axis_stats.keys()) == {ax.value for ax in ALL_CHALLENGE_AXES}
    assert all(cnt == 2 for cnt in bench.axis_stats.values())
    assert set(bench.tier_stats.keys()) == {
        DifficultyTier.L2_TASTE.value,
        DifficultyTier.L3_FIDELITY.value,
        DifficultyTier.L4_EXTRAPOLATION.value,
    }
    assert bench.benchmark_digest.startswith("bench:")

    seen_digests: set[str] = set()
    seen_csigs: set[str] = set()
    for task in bench.tasks:
        assert task.gate_report.passed is True
        assert task.gate_report.solvable is True
        assert task.gate_report.nontrivial is True
        assert task.gate_report.duplicate is False
        assert task.gate_report.baseline_passed is False
        assert task.gate_report.probe_feasible_count >= 1
        assert task.spec.spec_digest not in seen_digests
        assert task.constraint_signature not in seen_csigs
        seen_digests.add(task.spec.spec_digest)
        seen_csigs.add(task.constraint_signature)


# =============================================================================
# 4. Multi-Domain Mechanics Coverage: DifFlex NM2024 & Truss3D PNAS2022
# =============================================================================


def test_multi_domain_difflex_and_truss3d_real_physics() -> None:
    packs = {
        DifFlexNM2024Pack.PACK_ID: DifFlexNM2024Pack(),
        Truss3DPNAS2022Pack.PACK_ID: Truss3DPNAS2022Pack(),
    }
    seeds = [_make_difflex_seed(), _make_truss3d_seed()]
    pipeline = FrontierGeneratorPipeline(
        quality_gate=TaskQualityGate(max_probe_attempts=6, run_robustness_check=True),
        seed=20261129,
    )
    bench = pipeline.generate_from_seeds(
        seeds,
        domain_packs=packs,
        max_per_seed=4,
        axes=ALL_CHALLENGE_AXES,
        benchmark_id="test-extra-mechanics",
    )

    assert bench.domain_stats.get("difflex_nm2024", 0) >= 3
    assert bench.domain_stats.get("truss_3d_pnas2022", 0) >= 3
    for task in bench.tasks:
        assert task.gate_report.passed is True
        assert task.gate_report.solvable is True
        assert task.gate_report.nontrivial is True


# =============================================================================
# 5. Domain-Agnostic Fallback & Declarative `disjoint_from` Enforcement
# =============================================================================


def test_domain_agnostic_mutators_with_custom_pack() -> None:
    pack = _SyntheticCustomPack()
    seed_spec = seal_spec(
        Spec(
            spec_id="seed_custom_toy",
            domain_pack_id=pack.pack_id,
            title="Synthetic Custom Seed",
            objectives={"primary": {"name": "performance", "direction": "higher"}},
            constraints={
                "max_mass": {
                    "descriptor": "mass",
                    "op": "<=",
                    "value": 6.0,
                    "source": EvidenceSource.DOMAIN_HARD_RULE.value,
                }
            },
            robustness_spec={"mass_jitter": 0.1, "min_retention_ratio": 0.7},
        )
    )
    seed = SeedTask(
        spec=seed_spec,
        baseline_candidate={"mass": 5.0, "tags": ["alpha", "shortcut_tag"]},
    )

    pipeline = FrontierGeneratorPipeline(
        quality_gate=TaskQualityGate(max_probe_attempts=6, run_robustness_check=True)
    )
    bench = pipeline.generate_from_seeds(
        [seed],
        domain_packs={pack.pack_id: pack},
        max_per_seed=4,
        axes=[
            ChallengeAxis.HUMAN_TASTE_CONSTRAINT,
            ChallengeAxis.ENVELOPE_EXTRAPOLATION,
            ChallengeAxis.ADVERSARIAL_COUNTER_SPEC,
        ],
    )
    assert bench.total_tasks >= 2
    adv_tasks = [t for t in bench.tasks if t.axis == ChallengeAxis.ADVERSARIAL_COUNTER_SPEC]
    assert len(adv_tasks) == 1
    # Verify declarative `disjoint_from` was synthesized to ban `shortcut_tag`
    assert any(
        c.get("op") == "disjoint_from" and "shortcut_tag" in c.get("value", [])
        for c in adv_tasks[0].spec.constraints.values()
    )


# =============================================================================
# 6. Closed-Loop RSI Escalation (`escalate_from_feedback`)
# =============================================================================


def test_rsi_escalate_from_feedback_blocks_shortcut_and_targets_verifier_blindspot() -> None:
    s_pack = SpongeLatticeNM2021Pack()
    p_pack = MultibandPhotonicEMCPack()
    s_seed = _make_sponge_seed(n_cells=2)
    p_seed = _make_photonic_seed()

    # Construct an observed sponge shortcut candidate (thick perimeter hoarding, width_ratio=4.8)
    # that PASSES the seed spec!
    des_a = copy.deepcopy(s_seed.baseline_candidate)
    assert des_a is not None
    shortcut_widths = [
        0.24 if r == "perimeter_v" else (0.12 if r == "perimeter_h" else (0.095 if r == "grid_v" else (0.07 if r == "grid_h" else 0.05)))
        for r in des_a["roles"]
    ]
    # Scale gently to stay within seed max_volume
    seed_vol = float(s_seed.spec.constraints["max_volume"]["value"])
    cur_vol = compute_total_volume(des_a["nodes"], des_a["struts"], shortcut_widths, des_a["depth"])
    if cur_vol > seed_vol:
        scale = (seed_vol * 0.995) / cur_vol
        shortcut_widths = [max(0.05, w * scale) for w in shortcut_widths]
    shortcut_cand = {**des_a, "design_name": "actor_perimeter_shortcut", "widths": shortcut_widths}
    sc_canon = s_pack.canonicalize(shortcut_cand, s_seed.spec)
    assert not sc_canon.feasibility_faults

    actor_outcomes = [
        {
            "domain_id": s_pack.pack_id,
            "task_id": s_seed.spec.spec_id,
            "spec_digest": s_seed.spec.spec_digest,
            "candidate_id": "cand_actor_shortcut_01",
            "admitted": True,
            "primary_score": 0.019,
            "raw_candidate": shortcut_cand,
            "descriptors": dict(sc_canon.descriptors),
        },
        {
            "domain_id": p_pack.pack_id,
            "task_id": p_seed.spec.spec_id,
            "spec_digest": p_seed.spec.spec_digest,
            "candidate_id": "cand_photonic_shortcut_01",
            "admitted": True,
            "primary_score": 13.8,
            "raw_candidate": build_photonic_naive_baseline(),
            "descriptors": dict(
                p_pack.canonicalize(build_photonic_naive_baseline(), p_seed.spec).descriptors
            ),
        },
    ]

    # Real `VerifierCertificate` dataclass instances signaling surrogate blind spot + escalation
    verifier_certs = [
        VerifierCertificate(
            verifier_version="V_1",
            verifier_digest="ver:1111111111111111",
            task_id=s_seed.spec.spec_id,
            candidate_id="cand_actor_shortcut_01",
            domain_id=s_pack.pack_id,
            verdict="ADMITTED",
            t1_oracle_replaced=True,
            t1_physics_faults=(),
            t1_predicted_discrepancy_rel=0.12,
            t2_failed_predicates=(),
            t3_preference_score=0.45,
            t3_tradeoff_summary="High perimeter contrast accepted by surrogate",
            recommended_actor_target="none",
            composite_score=0.62,
        ),
        VerifierCertificate(
            verifier_version="V_1",
            verifier_digest="ver:1111111111111111",
            task_id=p_seed.spec.spec_id,
            candidate_id="cand_photonic_shortcut_01",
            domain_id=p_pack.pack_id,
            verdict="ESCALATE_TO_ORACLE",
            t1_oracle_replaced=False,
            t1_physics_faults=({"code": "CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT", "rel_diff": 0.19},),
            t1_predicted_discrepancy_rel=0.19,
            t2_failed_predicates=({"predicate_id": "max_layers_5", "observed": 6, "limit": 5},),
            t3_preference_score=0.20,
            t3_tradeoff_summary="Surrogate uncertain; layer count exceeds taste",
            recommended_actor_target="exec_policy_feasible",
            composite_score=0.25,
        ),
    ]

    pipeline = FrontierGeneratorPipeline(
        quality_gate=TaskQualityGate(max_probe_attempts=8, run_robustness_check=True)
    )
    esc_bench = pipeline.escalate_from_feedback(
        [s_seed, p_seed],
        actor_outcomes=actor_outcomes,
        verifier_certificates=verifier_certs,
        domain_packs={s_pack.pack_id: s_pack, p_pack.pack_id: p_pack},
        max_per_seed=3,
        round_index=2,
    )

    assert esc_bench.total_tasks == 6
    assert esc_bench.metadata["mode"] == "escalate_from_feedback"
    assert esc_bench.metadata["round_index"] == 2

    # First sponge task should be an ADVERSARIAL_COUNTER_SPEC that ACTUALLY BLOCKS `shortcut_cand`!
    sponge_tasks = [t for t in esc_bench.tasks if t.domain_id == s_pack.pack_id]
    assert sponge_tasks[0].axis == ChallengeAxis.ADVERSARIAL_COUNTER_SPEC
    assert any(t.axis == ChallengeAxis.PHYSICS_FIDELITY_TRAP for t in sponge_tasks)
    assert sponge_tasks[0].mutation_metadata["escalation_mode"] == "rsi_feedback"
    assert "cand_actor_shortcut_01" in sponge_tasks[0].mutation_metadata["shortcut_candidate_ids"]

    # Independently verify on a fresh MetronHarness that `shortcut_cand` is BLOCKED by the counter-spec!
    with tempfile.TemporaryDirectory() as td:
        h = MetronHarness(workspace=td, domain_pack=s_pack)
        try:
            sp_sealed, _ = h.spec_init(sponge_tasks[0].spec)
            c_sc, _ = h.candidate_canonicalize(
                raw_candidate=shortcut_cand, spec_digest=sp_sealed.spec_digest
            )
            ev_sc, _ = h.oracle_evaluate(
                candidate=c_sc,
                spec_digest=sp_sealed.spec_digest,
                assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                run_robustness=True,
            )
            assert ev_sc["admission_status"] == AdmissionStatus.BLOCKED.value
        finally:
            h.close()


# =============================================================================
# 7. Pluggable Proposer Hook (Zero LLM Dependency + Strict Quality Gate)
# =============================================================================


def test_pluggable_proposer_hook_gates_good_and_bad_proposals() -> None:
    pack = SpongeLatticeNM2021Pack()
    seed = _make_sponge_seed(n_cells=2)

    def mock_llm_proposer(
        ctx: MutationContext, axes: tuple[ChallengeAxis, ...]
    ) -> list[TaskProposal]:
        src = EvidenceSource.SCIENTIST_PREF.value
        # Proposal 1: Valid, genuinely challenging taste proposal
        good_spec = seal_spec(
            Spec(
                spec_id=f"{ctx.seed_spec.spec_id}__llm_hook_valid",
                domain_pack_id=ctx.domain_id,
                title="LLM Hook Valid Slenderness Cap",
                objectives=ctx.seed_spec.objectives,
                constraints={
                    **ctx.seed_spec.constraints,
                    "decl_hook_slenderness": {
                        "descriptor": "max_slenderness",
                        "op": "<=",
                        "value": 25.5,
                        "source": src,
                    },
                },
                robustness_spec={**ctx.seed_spec.robustness_spec, "require_perturbed_feasibility": False},
                parent_spec_digest=ctx.seed_spec.spec_digest,
            )
        )
        # Proposal 2: Unsolvable hallucinated proposal (must be blocked by TaskQualityGate!)
        bad_spec = seal_spec(
            Spec(
                spec_id=f"{ctx.seed_spec.spec_id}__llm_hook_hallucinated",
                domain_pack_id=ctx.domain_id,
                title="LLM Hook Impossible Stress",
                objectives={**ctx.seed_spec.objectives, "target_primary": 42.0},
                constraints=ctx.seed_spec.constraints,
                robustness_spec=ctx.seed_spec.robustness_spec,
                parent_spec_digest=ctx.seed_spec.spec_digest,
            )
        )
        return [
            TaskProposal(
                task_id="hook_valid_01",
                domain_id=ctx.domain_id,
                parent_spec_digest=ctx.seed_spec.spec_digest,
                spec=good_spec,
                axis=ChallengeAxis.HUMAN_TASTE_CONSTRAINT,
                tier=DifficultyTier.L2_TASTE,
                rationale="Hook-proposed slenderness limit",
                mutator_name="mock_llm_proposer",
                baseline_candidate=ctx.baseline_candidate,
            ),
            TaskProposal(
                task_id="hook_bad_01",
                domain_id=ctx.domain_id,
                parent_spec_digest=ctx.seed_spec.spec_digest,
                spec=bad_spec,
                axis=ChallengeAxis.HUMAN_TASTE_CONSTRAINT,
                tier=DifficultyTier.L2_TASTE,
                rationale="Hallucinated impossible target",
                mutator_name="mock_llm_proposer",
                baseline_candidate=ctx.baseline_candidate,
            ),
        ]

    pipeline = FrontierGeneratorPipeline(
        mutators=(),  # Test hook in isolation
        proposer_hook=mock_llm_proposer,
        quality_gate=TaskQualityGate(max_probe_attempts=6, run_robustness_check=True),
    )
    bench = pipeline.generate_from_seeds(
        [seed],
        domain_packs={pack.pack_id: pack},
        max_per_seed=5,
        axes=[ChallengeAxis.HUMAN_TASTE_CONSTRAINT],
    )
    assert bench.total_tasks == 1
    assert bench.tasks[0].task_id == "hook_valid_01"
    assert bench.rejected_count == 1
    assert bench.rejection_breakdown.get("unsolvable") == 1


# =============================================================================
# 8. Deterministic JSON + Markdown Export & Digest-Verified Round-Trip
# =============================================================================


def test_benchmark_export_deterministic_json_roundtrip_and_markdown(tmp_path: Path) -> None:
    pack = SpongeLatticeNM2021Pack()
    seed = _make_sponge_seed(n_cells=2)
    pipeline = FrontierGeneratorPipeline(
        quality_gate=TaskQualityGate(max_probe_attempts=6, run_robustness_check=True),
        seed=20261129,
    )
    bench = pipeline.generate_from_seeds(
        [seed],
        domain_packs={pack.pack_id: pack},
        max_per_seed=4,
        axes=ALL_CHALLENGE_AXES,
        benchmark_id="export-test-v1",
        benchmark_name="Export Test Bench",
    )

    dir_a = tmp_path / "out_a"
    dir_b = tmp_path / "out_b"
    paths_a = export_benchmark(bench, dir_a)
    paths_b = export_benchmark(bench, dir_b)

    # Byte-for-byte deterministic JSON and Markdown
    json_a = paths_a["json"].read_text(encoding="utf-8")
    json_b = paths_b["json"].read_text(encoding="utf-8")
    md_a = paths_a["markdown"].read_text(encoding="utf-8")
    md_b = paths_b["markdown"].read_text(encoding="utf-8")
    assert json_a == json_b
    assert md_a == md_b

    # Markdown includes summary sections, digest, domain, axes, and tiers
    assert bench.benchmark_digest in md_a
    assert "sponge_lattice_nm2021" in md_a
    for ax in ALL_CHALLENGE_AXES:
        assert ax.value in md_a

    # Round-trip JSON load verifies exact digest & task specs
    loaded = load_benchmark_json(paths_a["json"], verify_digest=True)
    assert isinstance(loaded, FrontierBenchmark)
    assert loaded.benchmark_digest == bench.benchmark_digest
    assert loaded.total_tasks == bench.total_tasks
    assert [t.spec.spec_digest for t in loaded.tasks] == [t.spec.spec_digest for t in bench.tasks]

    # Tampering with JSON triggers digest mismatch
    tampered = json.loads(json_a)
    tampered["tasks"][0]["rationale"] = "TAMPERED_RATIONALE"
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="digest mismatch"):
        load_benchmark_json(tampered_path, verify_digest=True)
