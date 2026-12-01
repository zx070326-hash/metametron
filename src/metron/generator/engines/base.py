"""Shared synthesis contract for built-in and LLM-driven metamaterial engines (`engines/base.py`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from metron.generator.schema import (
    TRACK_BLACKBOX_DISCOVERY,
    VALID_TRACKS,
    ConceptPrimitive,
    VerifierAuditReport,
    assert_method_neutral,
)
from metron.generator.verifier_audit import (
    audit_verifier_package,
    run_verifier_single,
)


@dataclass(frozen=True)
class HardnessConfig:
    """Continuous & structural difficulty knobs for backward witness-first synthesis."""

    hardness_level: int = 1
    target_tightness: float = 0.72
    perturbation_frac: float = 0.05
    n_coupled_objectives: int = 3
    de_cliche_seed: int = 0

    def escalate(self) -> HardnessConfig:
        """Return a strictly harder configuration for the next escalation round."""
        next_tight = min(0.95, max(self.target_tightness + 0.12, 1.0 - 0.45 * (1.0 - self.target_tightness)))
        next_pert = min(0.10, round(self.perturbation_frac + 0.015, 4))
        next_obj = min(4, self.n_coupled_objectives + 1)
        return HardnessConfig(
            hardness_level=self.hardness_level + 1,
            target_tightness=round(next_tight, 4),
            perturbation_frac=next_pert,
            n_coupled_objectives=next_obj,
            de_cliche_seed=self.de_cliche_seed,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "hardness_level": self.hardness_level,
            "target_tightness": self.target_tightness,
            "perturbation_frac": self.perturbation_frac,
            "n_coupled_objectives": self.n_coupled_objectives,
            "de_cliche_seed": self.de_cliche_seed,
        }


@dataclass(frozen=True)
class SynthesizedDraft:
    """Pre-audit synthesized task package containing problem spec, standalone verify.py, and witness."""

    family_id: str
    subdomain: str
    title: str
    concept_tags: tuple[str, ...]
    literature_anchors: tuple[str, ...]
    problem_statement: str
    candidate_schema: dict[str, Any]
    verifier_source: str
    witness_solution: dict[str, Any]
    witness_metrics: dict[str, Any]
    hardness: HardnessConfig
    metadata: dict[str, Any] = field(default_factory=dict)
    track: str = TRACK_BLACKBOX_DISCOVERY
    public_material_ids: tuple[str, ...] = ()
    public_materials: dict[str, Any] | None = None
    low_fidelity_baseline_source: str | None = None

    def __post_init__(self) -> None:
        if self.track not in VALID_TRACKS:
            raise ValueError(f"Unsupported track {self.track!r}; expected one of {VALID_TRACKS}")
        if not isinstance(self.public_material_ids, tuple):
            object.__setattr__(self, "public_material_ids", tuple(str(x) for x in self.public_material_ids))


class ExternalTaskSynthesizer(Protocol):
    """Protocol allowing external LLM proposers to synthesize novel metamaterial tasks."""

    def __call__(
        self,
        concepts: tuple[ConceptPrimitive, ...],
        hardness: HardnessConfig,
        seed: int,
    ) -> SynthesizedDraft: ...


def synthesize_from_llm_hook(
    hook: ExternalTaskSynthesizer | Callable[[tuple[ConceptPrimitive, ...], HardnessConfig, int], SynthesizedDraft],
    concepts: tuple[ConceptPrimitive, ...] | list[ConceptPrimitive],
    hardness: HardnessConfig,
    *,
    seed: int = 42,
    audit_random_samples: int = 64,
    timeout_sec: float = 10.0,
    max_random_pass_rate: float = 0.10,
) -> tuple[SynthesizedDraft, VerifierAuditReport, dict[str, Any]]:
    """Invoke an external LLM synthesizer hook and run full neutrality & 5-gate verification."""
    concept_tuple = tuple(concepts)
    draft = hook(concept_tuple, hardness, seed)
    assert_method_neutral(draft.title, field_name="title")
    assert_method_neutral(draft.problem_statement, field_name="problem_statement")

    audit = audit_verifier_package(
        draft.verifier_source,
        draft.candidate_schema,
        draft.witness_solution,
        random_samples=audit_random_samples,
        seed=seed,
        timeout_sec=timeout_sec,
        max_random_pass_rate=max_random_pass_rate,
    )
    witness_eval = (
        run_verifier_single(
            draft.verifier_source,
            draft.witness_solution,
            timeout_sec=timeout_sec,
            skip_ast_check=not audit.g1_ast_safe,
        )
        if audit.g1_ast_safe
        else {"ok": False, "report": {}}
    )
    return draft, audit, witness_eval.get("report", {})


__all__ = [
    "ExternalTaskSynthesizer",
    "HardnessConfig",
    "SynthesizedDraft",
    "synthesize_from_llm_hook",
]
