"""Tests for core epistemology: immutability, forbidden bindings, admission propagation, authority gate."""

from __future__ import annotations

from pathlib import Path

import pytest

from metron.core.admission import compute_admission_view
from metron.core.authority import AuthorityError
from metron.core.harness import MetronHarness
from metron.core.journal import ResearchIdentityError
from metron.core.types import (
    AdmissionStatus,
    AssessmentRole,
    AuthorityAction,
    Edge,
    EdgeKind,
    EvidenceSource,
    Spec,
)
from metron.domains.structural_truss_2d import StructuralTruss2DPack


def _make_spec() -> Spec:
    return Spec(
        spec_id="spec-epi-01",
        domain_pack_id=StructuralTruss2DPack.PACK_ID,
        title="Epistemology test spec",
        objectives={"primary": {"name": "compliance", "direction": "lower"}},
        constraints={
            "max_volume": {"value": 0.01, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
            "min_area": {"value": 5e-5, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
        },
        robustness_spec={"area_thinning_frac": 0.05, "load_tilt_deg": 5.0, "nodal_imperfection_m": 0.005},
    )


def _valid_truss(area: float = 1e-4) -> dict:
    return {
        "nodes": [[0.0, 0.0], [0.0, 1.0], [1.0, 0.5]],
        "bars": [[0, 2], [1, 2]],
        "areas": [area, area],
        "fixed_dofs": [0, 1, 2, 3],
        "loads": [[2, 0.0, -1000.0]],
        "youngs_modulus": 200e9,
        "yield_stress": 250e6,
        "density": 7850.0,
    }


def test_forbidden_bindings_and_immutability(tmp_path: Path) -> None:
    h = MetronHarness(workspace=tmp_path, domain_pack=StructuralTruss2DPack())
    try:
        # Forbidden binding key must fail at write time
        with pytest.raises(ValueError, match="Forbidden binding keys"):
            h.journal_record(
                kind="note",
                assessment_role=AssessmentRole.DIAGNOSTIC,
                subject_digest="subj:1",
                evidence_source=EvidenceSource.CONVENTION,
                edges=[],
                payload={"soundness": "sound"},
            )

        # Immutable content-addressed identity rewrite must raise ResearchIdentityError
        h.journal.put_record(
            record_id="fixed-rec-1",
            kind="note",
            assessment_role=AssessmentRole.DIAGNOSTIC,
            zone_c_digest=h.zone_c_digest,
            subject_digest="subj:1",
            evidence_source=EvidenceSource.CONVENTION,
            edges=[],
            payload={"x": 1},
            generation=h.next_generation(),
        )
        with pytest.raises(ResearchIdentityError):
            h.journal.put_record(
                record_id="fixed-rec-1",
                kind="note",
                assessment_role=AssessmentRole.DIAGNOSTIC,
                zone_c_digest=h.zone_c_digest,
                subject_digest="subj:1",
                evidence_source=EvidenceSource.CONVENTION,
                edges=[],
                payload={"x": 2},
                generation=h.next_generation(),
            )
    finally:
        h.close()


def test_diagnostic_membrane_and_relied_on_vs_used(tmp_path: Path) -> None:
    h = MetronHarness(workspace=tmp_path, domain_pack=StructuralTruss2DPack())
    try:
        spec, _ = h.spec_init(_make_spec())
        cand, _ = h.candidate_canonicalize(raw_candidate=_valid_truss(), spec_digest=spec.spec_digest)

        diag_ev, _ = h.oracle_evaluate(
            candidate=cand,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.DIAGNOSTIC,
        )
        assert diag_ev["admission_status"] == AdmissionStatus.DIAGNOSTIC_ONLY.value
        assert diag_ev["exact_rsi_admitted"] is False

        val_ev, _ = h.oracle_evaluate(
            candidate=cand,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
        )
        assert val_ev["admission_status"] == AdmissionStatus.ADMITTED.value
        assert val_ev["exact_rsi_admitted"] is True

        # Relying on a diagnostic premise MUST degrade admission across the membrane!
        bad_conclusion, _ = h.journal_record(
            kind="delivery",
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            subject_digest=cand.candidate_digest,
            evidence_source=EvidenceSource.CONVENTION,
            edges=[
                Edge(kind=EdgeKind.RELIED_ON, target_id=val_ev["record_id"]),
                Edge(kind=EdgeKind.RELIED_ON, target_id=diag_ev["record_id"]),
            ],
            payload={"claim": "leaky"},
        )
        bad_view, _ = h.journal_admission(bad_conclusion)
        assert bad_view.status == AdmissionStatus.DIAGNOSTIC_ONLY
        assert bad_view.exact_rsi_admitted is False

        # Using a diagnostic node as inspiration (`used` edge) does NOT contaminate `relied_on` admission!
        clean_conclusion, _ = h.journal_record(
            kind="delivery",
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            subject_digest=cand.candidate_digest,
            evidence_source=EvidenceSource.CONVENTION,
            edges=[
                Edge(kind=EdgeKind.RELIED_ON, target_id=val_ev["record_id"]),
                Edge(kind=EdgeKind.USED, target_id=diag_ev["record_id"], rationale="seed_inspiration"),
            ],
            payload={"claim": "clean"},
        )
        clean_view, _ = h.journal_admission(clean_conclusion)
        assert clean_view.status == AdmissionStatus.ADMITTED
        assert clean_view.exact_rsi_admitted is True

        # Tampered Zone C digest check degrades to UNVERIFIABLE
        tampered = compute_admission_view(
            h.journal, clean_conclusion, expected_zone_c_digest="zonec:tampered"
        )
        assert tampered.status == AdmissionStatus.UNVERIFIABLE
        assert tampered.exact_rsi_admitted is False
    finally:
        h.close()


def test_authority_gate_and_waiver_never_counts_as_rsi_win(tmp_path: Path) -> None:
    h = MetronHarness(workspace=tmp_path, domain_pack=StructuralTruss2DPack())
    try:
        spec, _ = h.spec_init(_make_spec())
        # Violates min_area hard feasibility (1e-5 < 5e-5)
        bad_cand, _ = h.candidate_canonicalize(
            raw_candidate=_valid_truss(area=1e-5), spec_digest=spec.spec_digest
        )
        assert len(bad_cand.feasibility_faults) > 0

        # High-fidelity call without grant MUST raise AuthorityError
        with pytest.raises(AuthorityError):
            h.oracle_evaluate(
                candidate=bad_cand,
                spec_digest=spec.spec_digest,
                assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                fidelity_tier="high_fidelity",
            )

        # Agent cannot self-sign a WAIVER
        with pytest.raises(AuthorityError, match="cannot be self-approved"):
            h.authority_request(
                action=AuthorityAction.WAIVER,
                subject_digest=bad_cand.candidate_digest,
                signer_role="agent",
                signer_id="host-llm",
                reason="self-waive",
            )

        # Scientist CAN sign a WAIVER, producing ADMITTED_UNDER_WAIVER — still FALSE for exact RSI win!
        grant, _ = h.authority_request(
            action=AuthorityAction.WAIVER,
            subject_digest=bad_cand.candidate_digest,
            signer_role="scientist",
            signer_id="dr-lin",
            reason="Exploratory thin strut exception",
        )
        ev, _ = h.oracle_evaluate(
            candidate=bad_cand,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            waiver_grant_id=grant.grant_id,
        )
        assert ev["admission_status"] == AdmissionStatus.ADMITTED_UNDER_WAIVER.value
        assert ev["exact_rsi_admitted"] is False

        # External Episodic Trace automatically recorded every call!
        traces = h.journal.list_trace_events()
        assert len(traces) >= 5
        assert any(t["status"] == "error" for t in traces)
    finally:
        h.close()
