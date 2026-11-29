"""Strict schemas for Artifact 1: Frontier Task Generator (`src/metron/generator/`).

Defines immutable, deterministically content-addressed schemas for Metron v2's
automated frontier scientific discovery task generator:
  - `ChallengeAxis`: 4 scientific challenge mutation axes
  - `DifficultyTier`: 4-level progressive difficulty ladder (L1_SEED -> L4_EXTRAPOLATION)
  - `SeedTask`: normalized seed problem carrying a base `Spec` and optional baseline/probe hints
  - `QualityGateReport`: machine-auditable solvability, non-triviality, and dedup verdict
  - `TaskProposal`: pre-gate mutated task candidate
  - `GeneratedTask`: quality-gated frontier task ready for Actor/Verifier benchmarking
  - `FrontierBenchmark`: curated multi-domain task suite with deterministic `benchmark_digest`
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from metron.core.digest import content_digest
from metron.core.types import Spec, utc_now_iso


class ChallengeAxis(str, Enum):
    """Four scientific challenge axes driving frontier task synthesis."""

    PHYSICS_FIDELITY_TRAP = "physics_fidelity_trap"
    HUMAN_TASTE_CONSTRAINT = "human_taste_constraint"
    ENVELOPE_EXTRAPOLATION = "envelope_extrapolation"
    ADVERSARIAL_COUNTER_SPEC = "adversarial_counter_spec"


class DifficultyTier(str, Enum):
    """Four-tier progressive scientific difficulty ladder."""

    L1_SEED = "L1_SEED"
    L2_TASTE = "L2_TASTE"
    L3_FIDELITY = "L3_FIDELITY"
    L4_EXTRAPOLATION = "L4_EXTRAPOLATION"


AXIS_DEFAULT_TIER: dict[ChallengeAxis, DifficultyTier] = {
    ChallengeAxis.HUMAN_TASTE_CONSTRAINT: DifficultyTier.L2_TASTE,
    ChallengeAxis.PHYSICS_FIDELITY_TRAP: DifficultyTier.L3_FIDELITY,
    ChallengeAxis.ENVELOPE_EXTRAPOLATION: DifficultyTier.L4_EXTRAPOLATION,
    ChallengeAxis.ADVERSARIAL_COUNTER_SPEC: DifficultyTier.L4_EXTRAPOLATION,
}

DIFFICULTY_TIER_ORDER: tuple[DifficultyTier, ...] = (
    DifficultyTier.L1_SEED,
    DifficultyTier.L2_TASTE,
    DifficultyTier.L3_FIDELITY,
    DifficultyTier.L4_EXTRAPOLATION,
)

ALL_CHALLENGE_AXES: tuple[ChallengeAxis, ...] = (
    ChallengeAxis.HUMAN_TASTE_CONSTRAINT,
    ChallengeAxis.PHYSICS_FIDELITY_TRAP,
    ChallengeAxis.ENVELOPE_EXTRAPOLATION,
    ChallengeAxis.ADVERSARIAL_COUNTER_SPEC,
)

_COSMETIC_CONSTRAINT_KEYS = frozenset({"citation", "description", "origin", "notes"})
_COSMETIC_OBJECTIVE_KEYS = frozenset({"description", "notes", "citation"})


def spec_payload_for_digest(spec: Spec) -> dict[str, Any]:
    """Return the exact canonical payload hashed by `MetronHarness.spec_init`."""
    return {
        "spec_id": spec.spec_id,
        "domain_pack_id": spec.domain_pack_id,
        "title": spec.title,
        "objectives": spec.objectives,
        "constraints": spec.constraints,
        "robustness_spec": spec.robustness_spec,
        "budget_limits": spec.budget_limits,
        "parent_spec_digest": spec.parent_spec_digest,
    }


def seal_spec(spec: Spec, *, recompute: bool = False) -> Spec:
    """Return a `Spec` with a deterministic `spec:...` digest matching `MetronHarness.spec_init`."""
    digest = (
        content_digest(spec_payload_for_digest(spec), prefix="spec")
        if (recompute or not spec.spec_digest)
        else spec.spec_digest
    )
    if digest == spec.spec_digest:
        return spec
    return Spec(
        spec_id=spec.spec_id,
        domain_pack_id=spec.domain_pack_id,
        title=spec.title,
        objectives=spec.objectives,
        constraints=spec.constraints,
        robustness_spec=spec.robustness_spec,
        budget_limits=spec.budget_limits,
        parent_spec_digest=spec.parent_spec_digest,
        spec_digest=digest,
        created_at=spec.created_at,
    )


def _strip_cosmetic_fields(obj: Any, drop_keys: frozenset[str]) -> Any:
    if isinstance(obj, dict):
        return {
            str(k): _strip_cosmetic_fields(v, drop_keys)
            for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))
            if str(k) not in drop_keys
        }
    if isinstance(obj, (list, tuple)):
        return [_strip_cosmetic_fields(v, drop_keys) for v in obj]
    return obj


def _normalize_constraint_for_signature(cname: str, cbody: dict[str, Any]) -> dict[str, Any]:
    cleaned = _strip_cosmetic_fields(cbody, _COSMETIC_CONSTRAINT_KEYS)
    # Canonicalize set-valued declarative constraints regardless of list ordering.
    op = str(cleaned.get("op", "")).strip()
    if op in ("subset_of", "disjoint_from", "in", "subset") and isinstance(
        cleaned.get("value"), (list, tuple, set, frozenset)
    ):
        cleaned["value"] = sorted(cleaned["value"], key=str)
    # Include the effective descriptor key so renamed wrapper keys with identical
    # declarative semantics hash identically.
    eff_desc = str(cleaned.get("descriptor") or cname).strip()
    cleaned["__effective_field__"] = eff_desc
    return cleaned


def compute_constraint_signature(spec: Spec) -> str:
    """Compute a semantic signature invariant to cosmetic `spec_id`/`title`/`citation` edits.

    Two specs that impose identical objectives, constraints (by effective field, operator,
    and threshold/set values), and robustness rules produce the exact same signature even
    if their `spec_id`, `title`, `budget_limits`, or prose citations differ.
    """
    norm_constraints = sorted(
        (
            _normalize_constraint_for_signature(cname, cbody)
            for cname, cbody in spec.constraints.items()
            if isinstance(cbody, dict)
        ),
        key=lambda item: (
            str(item.get("__effective_field__", "")),
            str(item.get("op", "")),
            str(item.get("value", "")),
        ),
    )
    norm_objectives = _strip_cosmetic_fields(spec.objectives, _COSMETIC_OBJECTIVE_KEYS)
    payload = {
        "domain_pack_id": spec.domain_pack_id,
        "objectives": norm_objectives,
        "constraints": norm_constraints,
        "robustness_spec": spec.robustness_spec,
    }
    return content_digest(payload, prefix="csig")


def spec_to_dict(spec: Spec, *, include_created_at: bool = True) -> dict[str, Any]:
    """Serialize a `Spec` to a plain JSON-compatible dictionary."""
    sealed = seal_spec(spec)
    out: dict[str, Any] = {
        "spec_id": sealed.spec_id,
        "domain_pack_id": sealed.domain_pack_id,
        "title": sealed.title,
        "objectives": sealed.objectives,
        "constraints": sealed.constraints,
        "robustness_spec": sealed.robustness_spec,
        "budget_limits": sealed.budget_limits,
        "parent_spec_digest": sealed.parent_spec_digest,
        "spec_digest": sealed.spec_digest,
    }
    if include_created_at:
        out["created_at"] = sealed.created_at
    return out


def spec_from_dict(data: dict[str, Any]) -> Spec:
    """Reconstruct a `Spec` from a dictionary produced by `spec_to_dict`."""
    sp = Spec(
        spec_id=str(data["spec_id"]),
        domain_pack_id=str(data["domain_pack_id"]),
        title=str(data.get("title", "")),
        objectives=dict(data.get("objectives", {})),
        constraints=dict(data.get("constraints", {})),
        robustness_spec=dict(data.get("robustness_spec", {})),
        budget_limits=dict(data.get("budget_limits", {})),
        parent_spec_digest=data.get("parent_spec_digest"),
        spec_digest=str(data.get("spec_digest", "")),
        created_at=str(data.get("created_at") or utc_now_iso()),
    )
    return seal_spec(sp)


@dataclass(frozen=True)
class SeedTask:
    """Normalized seed specification with optional default baseline and feasibility hints."""

    spec: Spec
    baseline_candidate: dict[str, Any] | None = None
    probe_candidates: tuple[dict[str, Any], ...] = ()
    validity_envelope: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "spec", seal_spec(self.spec))

    @property
    def domain_id(self) -> str:
        return self.spec.domain_pack_id

    @property
    def spec_digest(self) -> str:
        return self.spec.spec_digest

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec": spec_to_dict(self.spec),
            "baseline_candidate": self.baseline_candidate,
            "probe_candidates": list(self.probe_candidates),
            "validity_envelope": dict(self.validity_envelope),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class QualityGateReport:
    """Audit report emitted by `TaskQualityGate` for a proposed task."""

    passed: bool
    solvable: bool
    nontrivial: bool
    duplicate: bool
    probe_attempts: int
    probe_feasible_count: int
    baseline_passed: bool
    reasons: tuple[str, ...] = ()
    spec_valid: bool = True
    constraint_signature: str = ""
    baseline_faults: tuple[str, ...] = ()
    baseline_primary: float | None = None
    feasible_probe_primary_best: float | None = None
    oracle_calls_used: int = 0
    wall_sec: float = 0.0

    def to_dict(self, *, include_timing: bool = True) -> dict[str, Any]:
        out = asdict(self)
        out["reasons"] = list(self.reasons)
        out["baseline_faults"] = list(self.baseline_faults)
        if not include_timing:
            out.pop("wall_sec", None)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QualityGateReport:
        return cls(
            passed=bool(data["passed"]),
            solvable=bool(data["solvable"]),
            nontrivial=bool(data["nontrivial"]),
            duplicate=bool(data["duplicate"]),
            probe_attempts=int(data["probe_attempts"]),
            probe_feasible_count=int(data["probe_feasible_count"]),
            baseline_passed=bool(data["baseline_passed"]),
            reasons=tuple(str(r) for r in data.get("reasons", ())),
            spec_valid=bool(data.get("spec_valid", True)),
            constraint_signature=str(data.get("constraint_signature", "")),
            baseline_faults=tuple(str(f) for f in data.get("baseline_faults", ())),
            baseline_primary=(
                float(data["baseline_primary"])
                if data.get("baseline_primary") is not None
                else None
            ),
            feasible_probe_primary_best=(
                float(data["feasible_probe_primary_best"])
                if data.get("feasible_probe_primary_best") is not None
                else None
            ),
            oracle_calls_used=int(data.get("oracle_calls_used", 0)),
            wall_sec=float(data.get("wall_sec", 0.0)),
        )


@dataclass(frozen=True)
class TaskProposal:
    """Unvalidated frontier task proposal produced by a `SpecMutator` or proposer hook."""

    task_id: str
    domain_id: str
    parent_spec_digest: str
    spec: Spec
    axis: ChallengeAxis
    tier: DifficultyTier
    rationale: str
    mutation_metadata: dict[str, Any] = field(default_factory=dict)
    mutator_name: str = ""
    baseline_candidate: dict[str, Any] | None = None
    probe_candidates: tuple[dict[str, Any], ...] = ()
    created_at: str = field(default_factory=utc_now_iso)

    def __post_init__(self) -> None:
        if not isinstance(self.axis, ChallengeAxis):
            object.__setattr__(self, "axis", ChallengeAxis(self.axis))
        if not isinstance(self.tier, DifficultyTier):
            object.__setattr__(self, "tier", DifficultyTier(self.tier))
        object.__setattr__(self, "spec", seal_spec(self.spec))

    @property
    def constraint_signature(self) -> str:
        return compute_constraint_signature(self.spec)

    def to_generated_task(self, gate_report: QualityGateReport) -> GeneratedTask:
        """Promote a passing `TaskProposal` into an immutable `GeneratedTask`."""
        return GeneratedTask(
            task_id=self.task_id,
            domain_id=self.domain_id,
            parent_spec_digest=self.parent_spec_digest,
            spec=self.spec,
            axis=self.axis,
            tier=self.tier,
            rationale=self.rationale,
            mutation_metadata=dict(self.mutation_metadata),
            gate_report=gate_report,
            constraint_signature=gate_report.constraint_signature or self.constraint_signature,
            mutator_name=self.mutator_name,
            baseline_candidate=self.baseline_candidate,
            created_at=self.created_at,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "domain_id": self.domain_id,
            "parent_spec_digest": self.parent_spec_digest,
            "spec": spec_to_dict(self.spec),
            "axis": self.axis.value,
            "tier": self.tier.value,
            "rationale": self.rationale,
            "mutation_metadata": dict(self.mutation_metadata),
            "mutator_name": self.mutator_name,
            "constraint_signature": self.constraint_signature,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class GeneratedTask:
    """Quality-gated frontier task emitted by `FrontierGeneratorPipeline`."""

    task_id: str
    domain_id: str
    parent_spec_digest: str
    spec: Spec
    axis: ChallengeAxis
    tier: DifficultyTier
    rationale: str
    mutation_metadata: dict[str, Any]
    gate_report: QualityGateReport
    constraint_signature: str = ""
    mutator_name: str = ""
    baseline_candidate: dict[str, Any] | None = None
    created_at: str = field(default_factory=utc_now_iso)

    def __post_init__(self) -> None:
        if not isinstance(self.axis, ChallengeAxis):
            object.__setattr__(self, "axis", ChallengeAxis(self.axis))
        if not isinstance(self.tier, DifficultyTier):
            object.__setattr__(self, "tier", DifficultyTier(self.tier))
        sealed = seal_spec(self.spec)
        object.__setattr__(self, "spec", sealed)
        if not self.constraint_signature:
            csig = self.gate_report.constraint_signature or compute_constraint_signature(sealed)
            object.__setattr__(self, "constraint_signature", csig)

    def to_dict(
        self,
        *,
        include_timestamps: bool = True,
        include_baseline_candidate: bool = False,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {
            "task_id": self.task_id,
            "domain_id": self.domain_id,
            "parent_spec_digest": self.parent_spec_digest,
            "spec": spec_to_dict(self.spec, include_created_at=include_timestamps),
            "axis": self.axis.value,
            "tier": self.tier.value,
            "rationale": self.rationale,
            "mutation_metadata": dict(self.mutation_metadata),
            "mutator_name": self.mutator_name,
            "constraint_signature": self.constraint_signature,
            "gate_report": self.gate_report.to_dict(include_timing=include_timestamps),
        }
        if include_baseline_candidate and self.baseline_candidate is not None:
            out["baseline_candidate"] = self.baseline_candidate
        if include_timestamps:
            out["created_at"] = self.created_at
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GeneratedTask:
        return cls(
            task_id=str(data["task_id"]),
            domain_id=str(data["domain_id"]),
            parent_spec_digest=str(data["parent_spec_digest"]),
            spec=spec_from_dict(dict(data["spec"])),
            axis=ChallengeAxis(data["axis"]),
            tier=DifficultyTier(data["tier"]),
            rationale=str(data["rationale"]),
            mutation_metadata=dict(data.get("mutation_metadata", {})),
            gate_report=QualityGateReport.from_dict(dict(data["gate_report"])),
            constraint_signature=str(data.get("constraint_signature", "")),
            mutator_name=str(data.get("mutator_name", "")),
            baseline_candidate=data.get("baseline_candidate"),
            created_at=str(data.get("created_at") or utc_now_iso()),
        )


def compute_benchmark_digest(
    *,
    benchmark_id: str,
    name: str,
    version: str,
    tasks: tuple[GeneratedTask, ...],
) -> str:
    """Compute a deterministic content digest for a `FrontierBenchmark`."""
    payload = {
        "benchmark_id": benchmark_id,
        "name": name,
        "version": version,
        "tasks": [
            {
                "task_id": t.task_id,
                "domain_id": t.domain_id,
                "parent_spec_digest": t.parent_spec_digest,
                "spec_digest": t.spec.spec_digest,
                "constraint_signature": t.constraint_signature,
                "axis": t.axis.value,
                "tier": t.tier.value,
                "rationale": t.rationale,
                "mutation_metadata": t.mutation_metadata,
                "mutator_name": t.mutator_name,
            }
            for t in tasks
        ],
    }
    return content_digest(payload, prefix="bench")


@dataclass(frozen=True)
class FrontierBenchmark:
    """Structured collection of quality-gated frontier tasks (`Metron-Frontier Bench`)."""

    benchmark_id: str
    name: str
    version: str
    tasks: tuple[GeneratedTask, ...]
    metadata: dict[str, Any] = field(default_factory=dict)
    domain_stats: dict[str, int] = field(default_factory=dict)
    tier_stats: dict[str, int] = field(default_factory=dict)
    axis_stats: dict[str, int] = field(default_factory=dict)
    benchmark_digest: str = ""
    rejected_count: int = 0
    rejection_breakdown: dict[str, int] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)

    def __post_init__(self) -> None:
        tasks_tuple = tuple(self.tasks)
        object.__setattr__(self, "tasks", tasks_tuple)

        if not self.domain_stats:
            d_counts = Counter(t.domain_id for t in tasks_tuple)
            object.__setattr__(self, "domain_stats", dict(sorted(d_counts.items())))
        if not self.tier_stats:
            t_counts = Counter(t.tier.value for t in tasks_tuple)
            object.__setattr__(
                self,
                "tier_stats",
                {tier.value: t_counts[tier.value] for tier in DIFFICULTY_TIER_ORDER if t_counts[tier.value] > 0},
            )
        if not self.axis_stats:
            a_counts = Counter(t.axis.value for t in tasks_tuple)
            object.__setattr__(
                self,
                "axis_stats",
                {axis.value: a_counts[axis.value] for axis in ALL_CHALLENGE_AXES if a_counts[axis.value] > 0},
            )
        if not self.benchmark_digest:
            digest = compute_benchmark_digest(
                benchmark_id=self.benchmark_id,
                name=self.name,
                version=self.version,
                tasks=tasks_tuple,
            )
            object.__setattr__(self, "benchmark_digest", digest)

    @property
    def total_tasks(self) -> int:
        return len(self.tasks)

    def to_dict(
        self,
        *,
        include_timestamps: bool = False,
        include_baseline_candidates: bool = False,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema_version": "metron.frontier_bench.v1",
            "benchmark_id": self.benchmark_id,
            "name": self.name,
            "version": self.version,
            "benchmark_digest": self.benchmark_digest,
            "summary": {
                "total_tasks": len(self.tasks),
                "domains": sorted(self.domain_stats.keys()),
                "domain_stats": dict(self.domain_stats),
                "tier_stats": dict(self.tier_stats),
                "axis_stats": dict(self.axis_stats),
                "rejected_count": int(self.rejected_count),
                "rejection_breakdown": dict(sorted(self.rejection_breakdown.items())),
            },
            "metadata": dict(self.metadata),
            "tasks": [
                t.to_dict(
                    include_timestamps=include_timestamps,
                    include_baseline_candidate=include_baseline_candidates,
                )
                for t in self.tasks
            ],
        }
        if include_timestamps:
            out["created_at"] = self.created_at
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FrontierBenchmark:
        summary = dict(data.get("summary", {}))
        tasks = tuple(GeneratedTask.from_dict(t) for t in data.get("tasks", ()))
        return cls(
            benchmark_id=str(data["benchmark_id"]),
            name=str(data["name"]),
            version=str(data.get("version", "1.0.0")),
            tasks=tasks,
            metadata=dict(data.get("metadata", {})),
            domain_stats=dict(summary.get("domain_stats", data.get("domain_stats", {}))),
            tier_stats=dict(summary.get("tier_stats", data.get("tier_stats", {}))),
            axis_stats=dict(summary.get("axis_stats", data.get("axis_stats", {}))),
            benchmark_digest=str(data.get("benchmark_digest", "")),
            rejected_count=int(summary.get("rejected_count", data.get("rejected_count", 0))),
            rejection_breakdown=dict(
                summary.get("rejection_breakdown", data.get("rejection_breakdown", {}))
            ),
            created_at=str(data.get("created_at") or utc_now_iso()),
        )
