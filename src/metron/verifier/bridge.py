"""Live Physics Bridge connecting `MetronHarness` (Zone C) <-> `HybridVerifier` (v2).

Provides:
  - `candidate_record_from_metron(...)`: converts a live Zone C `CanonicalCandidate`,
    `OracleEvaluation`, and `Ruling` into a normalized `CandidateRecord` for T1/T2/T3
    evaluation without losing physics faults (`CORE_F01..F06`) or descriptors.
  - `inject_verifier_taste_into_spec(spec, verifier)`: compiles active T2 hard
    human-taste predicates directly into `spec.constraints` so Zone C enforces
    distilled human intuition natively with zero DomainPack edits.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping

from metron.core.types import CanonicalCandidate, OracleEvaluation, Ruling, Spec
from metron.verifier.hybrid import HybridVerifier
from metron.verifier.schema import CandidateRecord, VerifierSnapshot


def candidate_record_from_oracle_result(
    *,
    task_id: str,
    domain_id: str,
    candidate: CanonicalCandidate,
    oracle_result: Mapping[str, Any],
    oracle_discrepancy_rel: float = 0.0,
) -> CandidateRecord:
    """Convert `MetronHarness.oracle_evaluate(...)` dict output into a `CandidateRecord`."""
    faults: list[dict[str, Any]] = []
    for f in candidate.feasibility_faults:
        faults.append(
            {
                "code": f.code,
                "exactness": f.exactness.value,
                "consequence": f.consequence.value,
                "detail": f.message,
            }
        )
    for code in oracle_result.get("faults") or ():
        if not any(x["code"] == code for x in faults):
            faults.append({"code": str(code), "detail": f"Oracle ruling fault: {code}"})
    sec = oracle_result.get("secondary_metrics") or {}
    return CandidateRecord(
        candidate_id=candidate.candidate_digest,
        task_id=task_id,
        domain_id=domain_id,
        descriptors=dict(candidate.descriptors),
        metrics={str(k): float(v) for k, v in sec.items() if isinstance(v, (int, float))},
        primary_score=float(oracle_result.get("primary_metric", 0.0)),
        physics_faults=tuple(faults),
        oracle_fidelity_tier=str(oracle_result.get("fidelity_tier", "reference")),
        oracle_discrepancy_rel=float(oracle_discrepancy_rel),
        perturbed_feasible=bool(oracle_result.get("worst_case_feasible", True)),
        metadata={
            "spec_digest": str(oracle_result.get("spec_digest", "")),
            "admission_status": str(oracle_result.get("admission_status", "")),
        },
    )


def candidate_record_from_metron(
    *,
    task_id: str,
    domain_id: str,
    candidate: CanonicalCandidate,
    evaluation: OracleEvaluation,
    ruling: Ruling | None = None,
    oracle_discrepancy_rel: float = 0.0,
    perturbed_feasible: bool = True,
) -> CandidateRecord:
    """Convert live Zone C physics outputs into a `CandidateRecord` for `HybridVerifier`."""
    faults: list[dict[str, Any]] = []
    if ruling is not None:
        for f in ruling.faults:
            faults.append(
                {
                    "code": f.code,
                    "exactness": f.exactness.value,
                    "consequence": f.consequence.value,
                    "detail": f.message,
                }
            )
    return CandidateRecord(
        candidate_id=candidate.candidate_digest,
        task_id=task_id,
        domain_id=domain_id,
        descriptors=dict(candidate.descriptors),
        metrics=dict(evaluation.secondary_metrics),
        primary_score=float(evaluation.primary_metric),
        physics_faults=tuple(faults),
        oracle_fidelity_tier=str(evaluation.fidelity_tier),
        oracle_discrepancy_rel=float(oracle_discrepancy_rel),
        perturbed_feasible=bool(perturbed_feasible),
        metadata={"spec_digest": evaluation.spec_digest},
    )


def inject_verifier_taste_into_spec(
    spec: Spec,
    verifier: VerifierSnapshot | HybridVerifier,
) -> Spec:
    """Return a new `Spec` enriched with T2 hard human-taste predicates as declarative constraints."""
    hyb = verifier if isinstance(verifier, HybridVerifier) else HybridVerifier(verifier)
    compiled = hyb.export_declarative_constraints(domain_id=spec.domain_pack_id)
    merged = dict(spec.constraints)
    merged.update(compiled)
    return replace(spec, constraints=merged, spec_digest="")
