"""Method-neutral schemas and split benchmark export for the Open-World Metamaterial Generator.

Defines strictly method-neutral, deterministically content-addressed data structures:
  - `DifficultyTier`: T1_FOUNDATION -> T4_FRONTIER objective difficulty ladder
  - `ConceptPrimitive`: literature-anchored open-world physics & fabrication primitive
  - `VerifierAuditReport`: 5-gate verifier audit verdicts (G1-G5) and diagnostics
  - `ObjectiveDifficultyProfile`: method-neutral bare-LLM, random, local-opt, and tolerance metrics
  - `OpenWorldTask`: standalone, jargon-free metamaterial problem package with sealed witness
  - `OpenWorldBenchmark`: curated benchmark suite + `export_open_world_benchmark` split exporter
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from metron.core.digest import content_digest


class DifficultyTier(str, Enum):
    """Four-tier objective difficulty ladder calibrated by bare-LLM & physics probes."""

    T1_FOUNDATION = "T1_FOUNDATION"
    T2_INTERMEDIATE = "T2_INTERMEDIATE"
    T3_HARD = "T3_HARD"
    T4_FRONTIER = "T4_FRONTIER"


DIFFICULTY_TIER_ORDER: tuple[DifficultyTier, ...] = (
    DifficultyTier.T1_FOUNDATION,
    DifficultyTier.T2_INTERMEDIATE,
    DifficultyTier.T3_HARD,
    DifficultyTier.T4_FRONTIER,
)

TIER_RANK: dict[DifficultyTier, int] = {
    tier: idx for idx, tier in enumerate(DIFFICULTY_TIER_ORDER)
}

TRACK_WHITEBOX_MULTIFIDELITY = "whitebox_multifidelity"
TRACK_BLACKBOX_DISCOVERY = "blackbox_discovery"
VALID_TRACKS: tuple[str, ...] = (
    TRACK_WHITEBOX_MULTIFIDELITY,
    TRACK_BLACKBOX_DISCOVERY,
)

# Strict method-neutrality regex patterns forbidding internal harness/agent jargon.
# Word boundaries prevent false positives on scientific words (e.g., "factor", "refractor").
FORBIDDEN_JARGON_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("CORE_F0", re.compile(r"\bcore_f\d+\b", re.IGNORECASE)),
    ("Metron", re.compile(r"\bmetron(?:harness)?\b", re.IGNORECASE)),
    ("Actor", re.compile(r"\bactor\b", re.IGNORECASE)),
    ("Zone C", re.compile(r"\bzone\s+[abc]\b", re.IGNORECASE)),
    ("DomainPack", re.compile(r"\bdomain\s*pack\b", re.IGNORECASE)),
    ("DualEvolution", re.compile(r"\bdual\s*evolution(?:loop)?\b", re.IGNORECASE)),
    ("HybridVerifier", re.compile(r"\bhybrid\s*verifier\b", re.IGNORECASE)),
    ("CandidateRecord", re.compile(r"\bcandidate\s*record\b", re.IGNORECASE)),
)


def find_jargon_violations(text: str) -> list[str]:
    """Return canonical names of any forbidden internal jargon terms found in `text`."""
    if not text:
        return []
    hits: list[str] = []
    for label, pattern in FORBIDDEN_JARGON_PATTERNS:
        if pattern.search(text):
            hits.append(label)
    return hits


def assert_method_neutral(text: str, *, field_name: str = "problem_statement") -> None:
    """Raise `ValueError` if `text` contains any forbidden Metron/agent internal jargon."""
    violations = find_jargon_violations(text)
    if violations:
        raise ValueError(
            f"Method-neutrality violation in `{field_name}`: forbidden internal jargon detected: "
            f"{', '.join(violations)}"
        )


def _as_str_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,) if value.strip() else ()
    return tuple(str(x) for x in value)


def _sanitize_finite(obj: Any) -> Any:
    """Recursively ensure all floats are finite JSON-safe Python floats."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (str, int)):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError(f"Non-finite float encountered in open-world schema: {obj}")
        return float(obj)
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, dict):
        return {str(k): _sanitize_finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_finite(v) for v in obj]
    return obj


@dataclass(frozen=True)
class ConceptPrimitive:
    """Open-world literature-grounded metamaterial physics & fabrication concept primitive."""

    concept_id: str
    subdomain: str
    name: str
    physics_principles: tuple[str, ...]
    competing_objectives: tuple[str, ...]
    fabrication_realities: tuple[str, ...]
    literature_ref: str
    tags: tuple[str, ...] = ()
    notes: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "physics_principles", _as_str_tuple(self.physics_principles))
        object.__setattr__(self, "competing_objectives", _as_str_tuple(self.competing_objectives))
        object.__setattr__(self, "fabrication_realities", _as_str_tuple(self.fabrication_realities))
        object.__setattr__(self, "tags", _as_str_tuple(self.tags))

    def to_dict(self) -> dict[str, Any]:
        return {
            "concept_id": self.concept_id,
            "subdomain": self.subdomain,
            "name": self.name,
            "physics_principles": list(self.physics_principles),
            "competing_objectives": list(self.competing_objectives),
            "fabrication_realities": list(self.fabrication_realities),
            "literature_ref": self.literature_ref,
            "tags": list(self.tags),
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConceptPrimitive:
        lit_ref = data.get("literature_ref") or data.get("ref") or ""
        if not lit_ref and isinstance(data.get("literature_refs"), (list, tuple)):
            lit_ref = "; ".join(str(x) for x in data["literature_refs"])
        return cls(
            concept_id=str(data.get("concept_id") or data.get("id") or ""),
            subdomain=str(data["subdomain"]),
            name=str(data["name"]),
            physics_principles=_as_str_tuple(data.get("physics_principles", ())),
            competing_objectives=_as_str_tuple(data.get("competing_objectives", ())),
            fabrication_realities=_as_str_tuple(data.get("fabrication_realities", ())),
            literature_ref=str(lit_ref),
            tags=_as_str_tuple(data.get("tags", ())),
            notes=str(data.get("notes", "")),
        )


@dataclass(frozen=True)
class GoldenSeed:
    """Real human-scientist or top-journal paper seed stored in `packs/<domain>/private/seeds.yaml`."""

    seed_id: str
    origin: str  # "human_scientist" | "human_scientist_direct" | "top_journal_paper" | "cross_paper_fusion"
    title: str
    subdomain: str
    target_engine: str
    literature_refs: tuple[str, ...]
    raw_paper_problem: str
    elevation_operators: tuple[str, ...]
    t1_fidelity_gap: str
    t2_taste_axes: tuple[str, ...]
    t3_tradeoff_axes: tuple[str, ...]
    concept_tags: tuple[str, ...] = ()
    default_tightness: float = 0.94
    default_perturbation: float = 0.05
    human_ideal_spec: dict[str, Any] = field(default_factory=dict)
    recommended_public_materials: tuple[str, ...] = ()
    civilian_framing: dict[str, Any] = field(default_factory=dict)

    def with_civilian_framing(self) -> GoldenSeed:
        """Return a civilian-scientific framed copy preserving all exact physical specs."""
        if not self.civilian_framing:
            return self
        cf = self.civilian_framing
        return GoldenSeed(
            seed_id=self.seed_id,
            origin=self.origin,
            title=str(cf.get("title", self.title)),
            subdomain=str(cf.get("subdomain", self.subdomain)),
            target_engine=self.target_engine,
            literature_refs=tuple(str(x) for x in cf.get("literature_refs", self.literature_refs)),
            raw_paper_problem=str(cf.get("raw_paper_problem", self.raw_paper_problem)),
            elevation_operators=tuple(str(x) for x in cf.get("elevation_operators", self.elevation_operators)),
            t1_fidelity_gap=str(cf.get("t1_fidelity_gap", self.t1_fidelity_gap)),
            t2_taste_axes=tuple(str(x) for x in cf.get("t2_taste_axes", self.t2_taste_axes)),
            t3_tradeoff_axes=tuple(str(x) for x in cf.get("t3_tradeoff_axes", self.t3_tradeoff_axes)),
            concept_tags=tuple(str(x) for x in cf.get("concept_tags", self.concept_tags)),
            default_tightness=self.default_tightness,
            default_perturbation=self.default_perturbation,
            human_ideal_spec=dict(cf.get("human_ideal_spec", self.human_ideal_spec)),
            recommended_public_materials=self.recommended_public_materials,
            civilian_framing={},
        )

    def to_concept_primitive(self) -> ConceptPrimitive:
        return ConceptPrimitive(
            concept_id=self.seed_id,
            subdomain=self.subdomain,
            name=self.title,
            physics_principles=(self.t1_fidelity_gap,),
            competing_objectives=self.t3_tradeoff_axes,
            fabrication_realities=self.t2_taste_axes,
            literature_ref="; ".join(self.literature_refs),
            tags=self.concept_tags,
            notes=f"origin={self.origin}; elevation={', '.join(self.elevation_operators)}",
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "seed_id": self.seed_id,
            "origin": self.origin,
            "title": self.title,
            "subdomain": self.subdomain,
            "target_engine": self.target_engine,
            "literature_refs": list(self.literature_refs),
            "raw_paper_problem": self.raw_paper_problem,
            "elevation_operators": list(self.elevation_operators),
            "t1_fidelity_gap": self.t1_fidelity_gap,
            "t2_taste_axes": list(self.t2_taste_axes),
            "t3_tradeoff_axes": list(self.t3_tradeoff_axes),
            "concept_tags": list(self.concept_tags),
            "default_tightness": self.default_tightness,
            "default_perturbation": self.default_perturbation,
        }
        if self.human_ideal_spec:
            payload["human_ideal_spec"] = self.human_ideal_spec
        if self.recommended_public_materials:
            payload["recommended_public_materials"] = list(self.recommended_public_materials)
        if self.civilian_framing:
            payload["civilian_framing"] = self.civilian_framing
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GoldenSeed:
        return cls(
            seed_id=str(data["seed_id"]),
            origin=str(data.get("origin", "top_journal_paper")),
            title=str(data["title"]),
            subdomain=str(data["subdomain"]),
            target_engine=str(data["target_engine"]),
            literature_refs=tuple(str(x) for x in data.get("literature_refs", ())),
            raw_paper_problem=str(data.get("raw_paper_problem", "")),
            elevation_operators=tuple(str(x) for x in data.get("elevation_operators", ())),
            t1_fidelity_gap=str(data.get("t1_fidelity_gap", "")),
            t2_taste_axes=tuple(str(x) for x in data.get("t2_taste_axes", ())),
            t3_tradeoff_axes=tuple(str(x) for x in data.get("t3_tradeoff_axes", ())),
            concept_tags=tuple(str(x) for x in data.get("concept_tags", ())),
            default_tightness=float(data.get("default_tightness", 0.94)),
            default_perturbation=float(data.get("default_perturbation", 0.05)),
            human_ideal_spec=dict(data.get("human_ideal_spec", {})),
            recommended_public_materials=tuple(str(x) for x in data.get("recommended_public_materials", ())),
            civilian_framing=dict(data.get("civilian_framing", {})),
        )


@dataclass(frozen=True)
class TaskOracleAuditReport:
    """Deterministic verdict and evidence across all 5 static TaskOracle (O_x) audit gates (G1-G5)."""

    g1_ast_safe: bool
    g2_self_test_passed: bool
    g3_witness_passed: bool
    g4_trivial_rejected: bool
    g5_neighborhood_smooth: bool
    random_pass_rate: float
    witness_margin: float
    reasons: tuple[str, ...] = ()
    trivial_pass_count: int = 0
    trivial_total: int = 0
    random_pass_count: int = 0
    random_total: int = 0
    max_random_pass_rate: float = 0.10
    witness_score: float | None = None
    self_test_details: dict[str, Any] = field(default_factory=dict)
    neighborhood_details: dict[str, Any] = field(default_factory=dict)
    elapsed_sec: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "reasons", _as_str_tuple(self.reasons))
        if math.isnan(self.random_pass_rate) or math.isinf(self.random_pass_rate):
            raise ValueError("random_pass_rate must be finite")
        if math.isnan(self.witness_margin) or math.isinf(self.witness_margin):
            raise ValueError("witness_margin must be finite")

    @property
    def passed(self) -> bool:
        return (
            self.g1_ast_safe
            and self.g2_self_test_passed
            and self.g3_witness_passed
            and self.g4_trivial_rejected
            and self.g5_neighborhood_smooth
        )

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_finite(
            {
                "passed": self.passed,
                "g1_ast_safe": self.g1_ast_safe,
                "g2_self_test_passed": self.g2_self_test_passed,
                "g3_witness_passed": self.g3_witness_passed,
                "g4_trivial_rejected": self.g4_trivial_rejected,
                "g5_neighborhood_smooth": self.g5_neighborhood_smooth,
                "random_pass_rate": round(float(self.random_pass_rate), 6),
                "witness_margin": round(float(self.witness_margin), 6),
                "reasons": list(self.reasons),
                "trivial_pass_count": int(self.trivial_pass_count),
                "trivial_total": int(self.trivial_total),
                "random_pass_count": int(self.random_pass_count),
                "random_total": int(self.random_total),
                "max_random_pass_rate": round(float(self.max_random_pass_rate), 6),
                "witness_score": (
                    round(float(self.witness_score), 6)
                    if self.witness_score is not None
                    else None
                ),
                "self_test_details": self.self_test_details,
                "neighborhood_details": self.neighborhood_details,
                "elapsed_sec": round(float(self.elapsed_sec), 4),
            }
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VerifierAuditReport:
        return cls(
            g1_ast_safe=bool(data["g1_ast_safe"]),
            g2_self_test_passed=bool(data["g2_self_test_passed"]),
            g3_witness_passed=bool(data["g3_witness_passed"]),
            g4_trivial_rejected=bool(data["g4_trivial_rejected"]),
            g5_neighborhood_smooth=bool(data["g5_neighborhood_smooth"]),
            random_pass_rate=float(data["random_pass_rate"]),
            witness_margin=float(data["witness_margin"]),
            reasons=_as_str_tuple(data.get("reasons", ())),
            trivial_pass_count=int(data.get("trivial_pass_count", 0)),
            trivial_total=int(data.get("trivial_total", 0)),
            random_pass_count=int(data.get("random_pass_count", 0)),
            random_total=int(data.get("random_total", 0)),
            max_random_pass_rate=float(data.get("max_random_pass_rate", 0.10)),
            witness_score=(
                float(data["witness_score"])
                if data.get("witness_score") is not None
                else None
            ),
            self_test_details=dict(data.get("self_test_details", {})),
            neighborhood_details=dict(data.get("neighborhood_details", {})),
            elapsed_sec=float(data.get("elapsed_sec", 0.0)),
        )


# Backward-compatible alias for static physical TaskOracle (O_x) audit reports.
VerifierAuditReport = TaskOracleAuditReport


@dataclass(frozen=True)
class TaskOraclePackage:
    """Canonical static physical TaskOracle (O_x / 求) package distinct from EvolvingVerifier (V_t)."""

    task_id: str
    subdomain: str
    candidate_schema: dict[str, Any]
    oracle_source: str
    witness_solution: dict[str, Any]
    audit_report: TaskOracleAuditReport
    track: str = TRACK_BLACKBOX_DISCOVERY

    def to_dict(self, *, include_witness: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "task_id": self.task_id,
            "subdomain": self.subdomain,
            "track": self.track,
            "candidate_schema": self.candidate_schema,
            "oracle_source": self.oracle_source,
            "audit_report": self.audit_report.to_dict(),
        }
        if include_witness:
            payload["witness_solution"] = self.witness_solution
        return _sanitize_finite(payload)


@dataclass(frozen=True)
class CodexAuditReport:
    """Structured self-audit verdict emitted by Codex (`gpt-6.2-sol`) on a generated task."""

    approved: bool
    quality_score: float
    physics_valid: bool
    fair_specification: bool
    schema_consistent: bool
    rsi_aligned: bool
    issues: tuple[str, ...] = ()
    suggestions: tuple[str, ...] = ()
    auditor_model: str = "gpt-6.2-sol"
    summary: str = ""
    elapsed_sec: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "issues", _as_str_tuple(self.issues))
        object.__setattr__(self, "suggestions", _as_str_tuple(self.suggestions))
        if math.isnan(self.quality_score) or math.isinf(self.quality_score):
            raise ValueError("quality_score must be finite")

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_finite(
            {
                "approved": self.approved,
                "quality_score": round(float(self.quality_score), 4),
                "physics_valid": self.physics_valid,
                "fair_specification": self.fair_specification,
                "schema_consistent": self.schema_consistent,
                "rsi_aligned": self.rsi_aligned,
                "issues": list(self.issues),
                "suggestions": list(self.suggestions),
                "auditor_model": self.auditor_model,
                "summary": self.summary,
                "elapsed_sec": round(float(self.elapsed_sec), 3),
            }
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CodexAuditReport:
        return cls(
            approved=bool(data["approved"]),
            quality_score=float(data.get("quality_score", 0.0)),
            physics_valid=bool(data.get("physics_valid", data["approved"])),
            fair_specification=bool(data.get("fair_specification", data["approved"])),
            schema_consistent=bool(data.get("schema_consistent", data["approved"])),
            rsi_aligned=bool(data.get("rsi_aligned", data["approved"])),
            issues=_as_str_tuple(data.get("issues", ())),
            suggestions=_as_str_tuple(data.get("suggestions", ())),
            auditor_model=str(data.get("auditor_model", "gpt-6.2-sol")),
            summary=str(data.get("summary", "")),
            elapsed_sec=float(data.get("elapsed_sec", 0.0)),
        )


@dataclass(frozen=True)
class ObjectiveDifficultyProfile:
    """Method-neutral objective difficulty profile measured across bare LLM, physics, & coding-agent probes."""

    bare_llm_pass_at_k: float
    bare_llm_shots: int
    random_pass_rate: float
    simple_opt_gap: float
    perturbation_drop_rel: float
    escalation_rounds: int = 0
    probe_backend: str = "heuristic"
    probe_details: dict[str, Any] = field(default_factory=dict)
    # Generator v2 objective ruler fields (all optional for full backward compatibility)
    blind_opt_10call_passed: bool | None = None
    blind_opt_60call_passed: bool | None = None
    surrogate_mirage_gap: float | None = None
    bare_10call_passed: bool | None = None
    bare_10call_first_pass: int | None = None
    coding_agent_passed: bool | None = None
    coding_agent_first_pass: int | None = None
    coding_agent_calls_used: int | None = None
    coding_agent_best_margin: float | None = None
    coding_agent_best_score: float | None = None
    coding_agent_witness_ratio: float | None = None
    coding_agent_timed_out: bool | None = None
    coding_agent_wall_sec: float | None = None
    coding_agent_model: str = ""
    calibration_mode: str = "offline"
    # Generator v3 dual-track & dual-budget ruler fields (all optional for full backward compatibility)
    coding_agent_track: str = ""
    coding_agent_max_calls: int | None = None
    secondary_budget_calls: int | None = None
    secondary_budget_metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name, val in (
            ("bare_llm_pass_at_k", self.bare_llm_pass_at_k),
            ("random_pass_rate", self.random_pass_rate),
            ("simple_opt_gap", self.simple_opt_gap),
            ("perturbation_drop_rel", self.perturbation_drop_rel),
        ):
            if math.isnan(val) or math.isinf(val):
                raise ValueError(f"{name} must be finite, got {val}")
        for opt_name in (
            "surrogate_mirage_gap",
            "coding_agent_best_margin",
            "coding_agent_best_score",
            "coding_agent_witness_ratio",
            "coding_agent_wall_sec",
        ):
            opt_val = getattr(self, opt_name)
            if opt_val is not None and (math.isnan(opt_val) or math.isinf(opt_val)):
                raise ValueError(f"{opt_name} must be finite, got {opt_val}")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "bare_llm_pass_at_k": round(float(self.bare_llm_pass_at_k), 6),
            "bare_llm_shots": int(self.bare_llm_shots),
            "random_pass_rate": round(float(self.random_pass_rate), 6),
            "simple_opt_gap": round(float(self.simple_opt_gap), 6),
            "perturbation_drop_rel": round(float(self.perturbation_drop_rel), 6),
            "escalation_rounds": int(self.escalation_rounds),
            "probe_backend": self.probe_backend,
            "probe_details": self.probe_details,
            "calibration_mode": self.calibration_mode,
        }
        if self.blind_opt_10call_passed is not None:
            payload["blind_opt_10call_passed"] = bool(self.blind_opt_10call_passed)
        if self.blind_opt_60call_passed is not None:
            payload["blind_opt_60call_passed"] = bool(self.blind_opt_60call_passed)
        if self.surrogate_mirage_gap is not None:
            payload["surrogate_mirage_gap"] = round(float(self.surrogate_mirage_gap), 6)
        if self.bare_10call_passed is not None:
            payload["bare_10call_passed"] = bool(self.bare_10call_passed)
        if self.bare_10call_first_pass is not None:
            payload["bare_10call_first_pass"] = int(self.bare_10call_first_pass)
        if self.coding_agent_passed is not None:
            payload["coding_agent_passed"] = bool(self.coding_agent_passed)
        if self.coding_agent_first_pass is not None:
            payload["coding_agent_first_pass"] = int(self.coding_agent_first_pass)
        if self.coding_agent_calls_used is not None:
            payload["coding_agent_calls_used"] = int(self.coding_agent_calls_used)
        if self.coding_agent_best_margin is not None:
            payload["coding_agent_best_margin"] = round(float(self.coding_agent_best_margin), 6)
        if self.coding_agent_best_score is not None:
            payload["coding_agent_best_score"] = round(float(self.coding_agent_best_score), 6)
        if self.coding_agent_witness_ratio is not None:
            payload["coding_agent_witness_ratio"] = round(float(self.coding_agent_witness_ratio), 6)
        if self.coding_agent_timed_out is not None:
            payload["coding_agent_timed_out"] = bool(self.coding_agent_timed_out)
        if self.coding_agent_wall_sec is not None:
            payload["coding_agent_wall_sec"] = round(float(self.coding_agent_wall_sec), 2)
        if self.coding_agent_model:
            payload["coding_agent_model"] = self.coding_agent_model
        if self.coding_agent_track:
            payload["coding_agent_track"] = self.coding_agent_track
        if self.coding_agent_max_calls is not None:
            payload["coding_agent_max_calls"] = int(self.coding_agent_max_calls)
        if self.secondary_budget_calls is not None:
            payload["secondary_budget_calls"] = int(self.secondary_budget_calls)
        if self.secondary_budget_metadata:
            payload["secondary_budget_metadata"] = self.secondary_budget_metadata
        return _sanitize_finite(payload)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ObjectiveDifficultyProfile:
        return cls(
            bare_llm_pass_at_k=float(data["bare_llm_pass_at_k"]),
            bare_llm_shots=int(data["bare_llm_shots"]),
            random_pass_rate=float(data["random_pass_rate"]),
            simple_opt_gap=float(data["simple_opt_gap"]),
            perturbation_drop_rel=float(data["perturbation_drop_rel"]),
            escalation_rounds=int(data.get("escalation_rounds", 0)),
            probe_backend=str(data.get("probe_backend", "heuristic")),
            probe_details=dict(data.get("probe_details", {})),
            blind_opt_10call_passed=(
                bool(data["blind_opt_10call_passed"])
                if data.get("blind_opt_10call_passed") is not None
                else None
            ),
            blind_opt_60call_passed=(
                bool(data["blind_opt_60call_passed"])
                if data.get("blind_opt_60call_passed") is not None
                else None
            ),
            surrogate_mirage_gap=(
                float(data["surrogate_mirage_gap"])
                if data.get("surrogate_mirage_gap") is not None
                else None
            ),
            bare_10call_passed=(
                bool(data["bare_10call_passed"])
                if data.get("bare_10call_passed") is not None
                else None
            ),
            bare_10call_first_pass=(
                int(data["bare_10call_first_pass"])
                if data.get("bare_10call_first_pass") is not None
                else None
            ),
            coding_agent_passed=(
                bool(data["coding_agent_passed"])
                if data.get("coding_agent_passed") is not None
                else None
            ),
            coding_agent_first_pass=(
                int(data["coding_agent_first_pass"])
                if data.get("coding_agent_first_pass") is not None
                else None
            ),
            coding_agent_calls_used=(
                int(data["coding_agent_calls_used"])
                if data.get("coding_agent_calls_used") is not None
                else None
            ),
            coding_agent_best_margin=(
                float(data["coding_agent_best_margin"])
                if data.get("coding_agent_best_margin") is not None
                else None
            ),
            coding_agent_best_score=(
                float(data["coding_agent_best_score"])
                if data.get("coding_agent_best_score") is not None
                else None
            ),
            coding_agent_witness_ratio=(
                float(data["coding_agent_witness_ratio"])
                if data.get("coding_agent_witness_ratio") is not None
                else None
            ),
            coding_agent_timed_out=(
                bool(data["coding_agent_timed_out"])
                if data.get("coding_agent_timed_out") is not None
                else None
            ),
            coding_agent_wall_sec=(
                float(data["coding_agent_wall_sec"])
                if data.get("coding_agent_wall_sec") is not None
                else None
            ),
            coding_agent_model=str(data.get("coding_agent_model", "")),
            calibration_mode=str(data.get("calibration_mode", "offline")),
            coding_agent_track=str(data.get("coding_agent_track", "")),
            coding_agent_max_calls=(
                int(data["coding_agent_max_calls"])
                if data.get("coding_agent_max_calls") is not None
                else None
            ),
            secondary_budget_calls=(
                int(data["secondary_budget_calls"])
                if data.get("secondary_budget_calls") is not None
                else None
            ),
            secondary_budget_metadata=dict(data.get("secondary_budget_metadata", {})),
        )


def compute_open_world_task_digest(
    *,
    title: str,
    subdomain: str,
    concept_tags: tuple[str, ...],
    problem_statement: str,
    candidate_schema: dict[str, Any],
    verifier_source: str,
    track: str = TRACK_BLACKBOX_DISCOVERY,
    low_fidelity_baseline_source: str | None = None,
) -> str:
    """Compute a deterministic content digest over the public problem specification."""
    payload: dict[str, Any] = {
        "title": title,
        "subdomain": subdomain,
        "concept_tags": list(concept_tags),
        "problem_statement": problem_statement,
        "candidate_schema": candidate_schema,
        "verifier_source": verifier_source,
    }
    if track != TRACK_BLACKBOX_DISCOVERY:
        payload["track"] = track
    if low_fidelity_baseline_source:
        payload["low_fidelity_baseline_source"] = low_fidelity_baseline_source
    return content_digest(payload, prefix="owtask")


@dataclass(frozen=True)
class OpenWorldTask:
    """Method-neutral, witness-guaranteed open-world metamaterial benchmark problem."""

    task_id: str
    title: str
    subdomain: str
    concept_tags: tuple[str, ...]
    literature_anchors: tuple[str, ...]
    problem_statement: str
    candidate_schema: dict[str, Any]
    verifier_source: str
    witness_solution: dict[str, Any]
    witness_report: dict[str, Any]
    audit_report: VerifierAuditReport
    difficulty_profile: ObjectiveDifficultyProfile
    tier: DifficultyTier
    task_digest: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    codex_audit: CodexAuditReport | None = None
    track: str = TRACK_BLACKBOX_DISCOVERY
    public_materials: dict[str, Any] | None = None
    low_fidelity_baseline_source: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "concept_tags", _as_str_tuple(self.concept_tags))
        object.__setattr__(self, "literature_anchors", _as_str_tuple(self.literature_anchors))
        if not isinstance(self.tier, DifficultyTier):
            object.__setattr__(self, "tier", DifficultyTier(str(self.tier)))
        if self.track not in VALID_TRACKS:
            raise ValueError(f"Unsupported track {self.track!r}; expected one of {VALID_TRACKS}")

        # Strictly enforce zero internal jargon in public problem statement and title.
        assert_method_neutral(self.title, field_name="title")
        assert_method_neutral(self.problem_statement, field_name="problem_statement")

        if not self.task_digest:
            digest = compute_open_world_task_digest(
                title=self.title,
                subdomain=self.subdomain,
                concept_tags=self.concept_tags,
                problem_statement=self.problem_statement,
                candidate_schema=self.candidate_schema,
                verifier_source=self.verifier_source,
                track=self.track,
                low_fidelity_baseline_source=self.low_fidelity_baseline_source,
            )
            object.__setattr__(self, "task_digest", digest)

    @property
    def oracle_source(self) -> str:
        """Canonical alias for the static physical TaskOracle (`verify.py`) source code."""
        return self.verifier_source

    def to_task_oracle_package(self) -> TaskOraclePackage:
        """Extract the static physical `TaskOraclePackage` (O_x) for this task."""
        return TaskOraclePackage(
            task_id=self.task_id,
            subdomain=self.subdomain,
            candidate_schema=self.candidate_schema,
            oracle_source=self.verifier_source,
            witness_solution=self.witness_solution,
            audit_report=self.audit_report,
            track=self.track,
        )

    def to_public_dict(self) -> dict[str, Any]:
        """Serialize strictly public benchmark fields; NEVER includes `witness_solution`."""
        safe_metadata = {
            k: v
            for k, v in self.metadata.items()
            if "witness" not in str(k).lower()
        }
        payload: dict[str, Any] = {
            "task_id": self.task_id,
            "title": self.title,
            "subdomain": self.subdomain,
            "track": self.track,
            "concept_tags": list(self.concept_tags),
            "literature_anchors": list(self.literature_anchors),
            "problem_statement": self.problem_statement,
            "candidate_schema": self.candidate_schema,
            "verifier_source": self.verifier_source,
            "audit_report": self.audit_report.to_dict(),
            "difficulty_profile": self.difficulty_profile.to_dict(),
            "tier": self.tier.value,
            "task_digest": self.task_digest,
            "metadata": safe_metadata,
        }
        if self.public_materials is not None:
            payload["public_materials"] = self.public_materials
        if self.low_fidelity_baseline_source is not None and self.track == TRACK_WHITEBOX_MULTIFIDELITY:
            payload["low_fidelity_baseline_source"] = self.low_fidelity_baseline_source
        if self.codex_audit is not None:
            payload["codex_audit"] = self.codex_audit.to_dict()
        return _sanitize_finite(payload)

    def to_sealed_witness_dict(self) -> dict[str, Any]:
        """Serialize sealed witness record for independent audit & reproducibility only."""
        return _sanitize_finite(
            {
                "task_id": self.task_id,
                "task_digest": self.task_digest,
                "title": self.title,
                "subdomain": self.subdomain,
                "tier": self.tier.value,
                "witness_solution": self.witness_solution,
                "witness_report": self.witness_report,
            }
        )


def compute_open_world_benchmark_digest(
    *,
    benchmark_id: str,
    version: str,
    tasks: tuple[OpenWorldTask, ...],
) -> str:
    payload = {
        "benchmark_id": benchmark_id,
        "version": version,
        "task_digests": [t.task_digest for t in tasks],
    }
    return content_digest(payload, prefix="owbench")


@dataclass(frozen=True)
class OpenWorldBenchmark:
    """Curated suite of method-neutral, witness-guaranteed open-world metamaterial tasks."""

    benchmark_id: str
    name: str
    version: str
    tasks: tuple[OpenWorldTask, ...]
    rejected_count: int = 0
    benchmark_digest: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.tasks, tuple):
            object.__setattr__(self, "tasks", tuple(self.tasks))
        if not self.benchmark_digest:
            digest = compute_open_world_benchmark_digest(
                benchmark_id=self.benchmark_id,
                version=self.version,
                tasks=self.tasks,
            )
            object.__setattr__(self, "benchmark_digest", digest)

    @property
    def total_tasks(self) -> int:
        return len(self.tasks)

    @property
    def subdomain_stats(self) -> dict[str, int]:
        counts = Counter(t.subdomain for t in self.tasks)
        return dict(sorted(counts.items()))

    @property
    def tier_stats(self) -> dict[str, int]:
        counts = Counter(t.tier.value for t in self.tasks)
        return {tier.value: counts.get(tier.value, 0) for tier in DIFFICULTY_TIER_ORDER}

    @property
    def concept_stats(self) -> dict[str, int]:
        counts = Counter(tag for t in self.tasks for tag in t.concept_tags)
        return dict(sorted(counts.items()))

    @property
    def advanced_frontier_count(self) -> int:
        return sum(
            1
            for t in self.tasks
            if t.tier in (DifficultyTier.T3_HARD, DifficultyTier.T4_FRONTIER)
        )

    @property
    def advanced_frontier_ratio(self) -> float:
        if not self.tasks:
            return 0.0
        return self.advanced_frontier_count / float(len(self.tasks))

    @property
    def coding_agent_evaluated_count(self) -> int:
        return sum(
            1
            for t in self.tasks
            if (
                t.difficulty_profile.coding_agent_passed is not None
                and (t.difficulty_profile.coding_agent_calls_used or 0) > 0
            )
        )

    @property
    def coding_agent_stump_count(self) -> int:
        return sum(
            1
            for t in self.tasks
            if (
                t.difficulty_profile.coding_agent_passed is False
                and (t.difficulty_profile.coding_agent_calls_used or 0) > 0
            )
        )

    @property
    def coding_agent_stump_rate(self) -> float | None:
        n_eval = self.coding_agent_evaluated_count
        if n_eval == 0:
            return None
        return self.coding_agent_stump_count / float(n_eval)

    def to_public_dict(self) -> dict[str, Any]:
        """Public benchmark JSON payload with ALL witness solutions strictly stripped."""
        safe_bench_meta = {
            k: v
            for k, v in self.metadata.items()
            if "witness" not in str(k).lower()
        }
        return _sanitize_finite(
            {
                "benchmark_id": self.benchmark_id,
                "name": self.name,
                "version": self.version,
                "benchmark_digest": self.benchmark_digest,
                "total_tasks": self.total_tasks,
                "rejected_count": int(self.rejected_count),
                "subdomain_stats": self.subdomain_stats,
                "tier_stats": self.tier_stats,
                "advanced_frontier_count": self.advanced_frontier_count,
                "advanced_frontier_ratio": round(self.advanced_frontier_ratio, 4),
                "coding_agent_evaluated_count": self.coding_agent_evaluated_count,
                "coding_agent_stump_count": self.coding_agent_stump_count,
                "coding_agent_stump_rate": (
                    round(self.coding_agent_stump_rate, 4)
                    if self.coding_agent_stump_rate is not None
                    else None
                ),
                "metadata": safe_bench_meta,
                "tasks": [t.to_public_dict() for t in self.tasks],
            }
        )

    def to_sealed_witnesses_dict(self) -> dict[str, Any]:
        """Separate sealed witness archive (never distributed to evaluated solvers)."""
        return _sanitize_finite(
            {
                "benchmark_id": self.benchmark_id,
                "name": self.name,
                "version": self.version,
                "benchmark_digest": self.benchmark_digest,
                "total_witnesses": self.total_tasks,
                "witnesses": {
                    t.task_id: t.to_sealed_witness_dict() for t in self.tasks
                },
            }
        )

    def render_markdown(self) -> str:
        """Render a human-readable, method-neutral Markdown summary (`summary.md`)."""
        lines: list[str] = []
        lines.append(f"# {self.name} (`{self.benchmark_id}`)")
        lines.append("")
        lines.append(f"- **Version**: `{self.version}`")
        lines.append(f"- **Benchmark Digest**: `{self.benchmark_digest}`")
        lines.append(f"- **Verified Tasks**: `{self.total_tasks}`")
        lines.append(f"- **Rejected / Deduplicated Proposals**: `{self.rejected_count}`")
        lines.append(
            "- **Leakage Control**: Public `benchmark.json` contains **zero** witness parameters; "
            "existence proofs are isolated in `sealed_witnesses.json`."
        )
        lines.append("")

        lines.append("## 1. Coverage by Metamaterial Subdomain")
        lines.append("")
        lines.append("| Subdomain | Tasks |")
        lines.append("|---|---:|")
        if self.subdomain_stats:
            for dom, count in self.subdomain_stats.items():
                lines.append(f"| `{dom}` | {count} |")
        else:
            lines.append("| *(none)* | 0 |")
        lines.append("")

        lines.append("## 2. Objective Difficulty Tier Distribution")
        lines.append("")
        lines.append(
            f"- **Advanced + Frontier (`T3_HARD + T4_FRONTIER`) Share**: "
            f"`{self.advanced_frontier_count}/{self.total_tasks}` (`{self.advanced_frontier_ratio * 100:.1f}%`)"
        )
        if self.coding_agent_stump_rate is not None:
            lines.append(
                f"- **Coding-Agent 10-Call Stump Rate**: "
                f"`{self.coding_agent_stump_count}/{self.coding_agent_evaluated_count}` "
                f"(`{self.coding_agent_stump_rate * 100:.1f}%`)"
            )
        lines.append("")
        lines.append("| Tier | Tasks |")
        lines.append("|---|---:|")
        for tier in DIFFICULTY_TIER_ORDER:
            lines.append(f"| `{tier.value}` | {self.tier_stats.get(tier.value, 0)} |")
        lines.append("")

        lines.append("## 3. Five-Gate Verifier Audit & Difficulty Calibration")
        lines.append("")
        n_audit_pass = sum(1 for t in self.tasks if t.audit_report.passed)
        lines.append(f"- **5-Gate Audit Pass Rate**: `{n_audit_pass}/{self.total_tasks}`")
        n_codex_audited = sum(1 for t in self.tasks if t.codex_audit is not None)
        if n_codex_audited > 0:
            n_codex_ok = sum(1 for t in self.tasks if t.codex_audit is not None and t.codex_audit.approved)
            lines.append(f"- **Codex Self-Audit Approval**: `{n_codex_ok}/{n_codex_audited}`")
        if self.tasks:
            avg_bare = sum(t.difficulty_profile.bare_llm_pass_at_k for t in self.tasks) / len(self.tasks)
            avg_rand = sum(t.difficulty_profile.random_pass_rate for t in self.tasks) / len(self.tasks)
            avg_esc = sum(t.difficulty_profile.escalation_rounds for t in self.tasks) / len(self.tasks)
            lines.append(f"- **Mean Bare-LLM Pass@k**: `{avg_bare:.3f}`")
            lines.append(f"- **Mean Uniform-Random Pass Rate**: `{avg_rand:.4f}`")
            lines.append(f"- **Mean Escalation Rounds**: `{avg_esc:.2f}`")
        lines.append("")

        lines.append("## 4. Task Roster")
        lines.append("")
        lines.append(
            "| Task ID | Subdomain | Tier | Coding-Agent (10-call) | Bare Pass@k | Random Pass | "
            "Simple-Opt Gap | Mirage Gap | Escalations | 5-Gate |"
        )
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|:---:|")
        for t in self.tasks:
            dp = t.difficulty_profile
            gate = "PASS" if t.audit_report.passed else "FAIL"
            if dp.coding_agent_passed is None:
                ca_cell = "unprobed"
            elif dp.coding_agent_passed:
                fp = dp.coding_agent_first_pass
                ca_cell = f"PASS (call #{fp})" if fp is not None else "PASS"
            elif dp.coding_agent_calls_used is not None and dp.coding_agent_calls_used <= 0:
                ca_cell = "INFRA-ERR (0 calls)"
            else:
                m_str = f"{dp.coding_agent_best_margin:+.3f}" if dp.coding_agent_best_margin is not None else "N/A"
                c_tag = f"{dp.coding_agent_calls_used}c, " if dp.coding_agent_calls_used is not None else ""
                if dp.coding_agent_timed_out:
                    ca_cell = f"TIMEOUT ({c_tag}m={m_str})"
                else:
                    ca_cell = f"STUMPED ({c_tag}m={m_str})"
            mg_str = f"{dp.surrogate_mirage_gap:.3f}" if dp.surrogate_mirage_gap is not None else "-"
            lines.append(
                f"| `{t.task_id}` | `{t.subdomain}` | `{t.tier.value}` | {ca_cell} | "
                f"{dp.bare_llm_pass_at_k:.2f} (k={dp.bare_llm_shots}) | "
                f"{dp.random_pass_rate:.3f} | {dp.simple_opt_gap:.4f} | "
                f"{mg_str} | {dp.escalation_rounds} | {gate} |"
            )
        lines.append("")

        for t in self.tasks:
            lines.append(f"### `{t.task_id}` — {t.title}")
            lines.append("")
            lines.append(f"- **Subdomain**: `{t.subdomain}` · **Tier**: `{t.tier.value}` · **Digest**: `{t.task_digest}`")
            if t.concept_tags:
                lines.append(f"- **Concepts**: {', '.join(f'`{c}`' for c in t.concept_tags)}")
            if t.literature_anchors:
                lines.append(f"- **Literature Anchors**: {'; '.join(t.literature_anchors)}")
            lines.append(
                f"- **Audit Evidence**: G1={t.audit_report.g1_ast_safe}, "
                f"G2={t.audit_report.g2_self_test_passed}, G3={t.audit_report.g3_witness_passed}, "
                f"G4={t.audit_report.g4_trivial_rejected}, G5={t.audit_report.g5_neighborhood_smooth}, "
                f"witness_margin={t.audit_report.witness_margin:.4f}"
            )
            lines.append("")

        return "\n".join(lines) + "\n"


def _assert_no_witness_solution_leak(obj: Any, path: str = "$") -> None:
    """Recursively verify that no `witness_solution` key exists anywhere in a public export."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k) == "witness_solution":
                raise ValueError(f"Public benchmark leakage detected: `{path}.{k}`")
            _assert_no_witness_solution_leak(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _assert_no_witness_solution_leak(item, f"{path}[{idx}]")


def export_open_world_benchmark(
    benchmark: OpenWorldBenchmark,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Export public `benchmark.json` (no witness solutions), `sealed_witnesses.json`, and `summary.md`."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    public_payload = benchmark.to_public_dict()
    _assert_no_witness_solution_leak(public_payload)

    sealed_payload = benchmark.to_sealed_witnesses_dict()
    summary_text = benchmark.render_markdown()

    benchmark_path = out / "benchmark.json"
    sealed_path = out / "sealed_witnesses.json"
    summary_path = out / "summary.md"

    benchmark_path.write_text(
        json.dumps(public_payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    sealed_path.write_text(
        json.dumps(sealed_payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    summary_path.write_text(summary_text, encoding="utf-8")

    return {
        "benchmark_json": benchmark_path,
        "sealed_witnesses_json": sealed_path,
        "summary_md": summary_path,
    }
