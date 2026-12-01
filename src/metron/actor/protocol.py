"""Domain-agnostic Evolving Agent, Scientific Design Task, and Honest Cost Contracts.

Shared identically across Artifact 2 (`DualEvolutionActor`) and ALL 5 academic
Self-Evolving Agent baselines (`Memory`, `Skill`, `Tool`, `Decomp`, `Orchestrate`)
plus `Cold-Start` and ablations, guaranteeing budget fairness and apples-to-apples
evaluation under identical tasks, evaluators, and blind ground truth.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import random
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

from metron.verifier.schema import CandidateRecord, VerifierCertificate


@dataclass(frozen=True)
class EvolutionCost:
    """Honest full-cost accounting across solving, verification, and meta-evolution."""

    exact_oracle_calls: int = 0
    surrogate_evals: int = 0
    verifier_evals: int = 0
    human_queries: int = 0
    llm_tokens: int = 0
    meta_tokens: int = 0
    wall_sec: float = 0.0

    def __add__(self, other: EvolutionCost) -> EvolutionCost:
        return EvolutionCost(
            exact_oracle_calls=self.exact_oracle_calls + other.exact_oracle_calls,
            surrogate_evals=self.surrogate_evals + other.surrogate_evals,
            verifier_evals=self.verifier_evals + other.verifier_evals,
            human_queries=self.human_queries + other.human_queries,
            llm_tokens=self.llm_tokens + other.llm_tokens,
            meta_tokens=self.meta_tokens + other.meta_tokens,
            wall_sec=self.wall_sec + other.wall_sec,
        )

    @property
    def total_cost_units(self) -> float:
        """Weighted scalar cost penalizing expensive exact oracle & human queries honestly."""
        return (
            10.0 * float(self.exact_oracle_calls)
            + 20.0 * float(self.human_queries)
            + 0.2 * float(self.surrogate_evals)
            + 0.1 * float(self.verifier_evals)
            + float(self.llm_tokens + self.meta_tokens) / 1000.0
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["total_cost_units"] = round(self.total_cost_units, 4)
        return d


@dataclass(frozen=True)
class DesignTask:
    """Domain-agnostic scientific design task evaluated by any evolving agent.

    Supports BOTH:
      1. Curated multi-candidate design spaces backed by real Zone C physics
         evaluations (`candidate_pool`), AND
      2. Dynamic parametric candidate generators (`candidate_sampler(n, rng, hints)`).

    Ground-truth fields (`ground_truth_fn` or `ground_truth_pass`) are strictly
    withheld from agents during solving and used ONLY by the outer benchmark
    auditor to score blind Exact-Oracle + Human-Scientist success!
    """

    task_id: str
    domain_id: str
    title: str
    prompt: str
    candidate_pool: tuple[CandidateRecord, ...] = ()
    candidate_sampler: Callable[[int, random.Random, Mapping[str, Any]], Sequence[CandidateRecord]] | None = None
    exact_oracle_fn: Callable[[CandidateRecord], CandidateRecord] | None = None
    ground_truth_admit: Mapping[str, bool] = field(default_factory=dict)
    ground_truth_score: Mapping[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def available_candidates(
        self,
        *,
        n_samples: int = 32,
        rng: random.Random | None = None,
        hints: Mapping[str, Any] = {},
    ) -> list[CandidateRecord]:
        pool = list(self.candidate_pool)
        if self.candidate_sampler is not None:
            r = rng if rng is not None else random.Random(0)
            pool.extend(self.candidate_sampler(n_samples, r, hints))
        # Deduplicate preserving order
        seen: set[str] = set()
        out: list[CandidateRecord] = []
        for c in pool:
            if c.candidate_id not in seen:
                seen.add(c.candidate_id)
                out.append(c)
        return out

    def check_ground_truth(self, candidate: CandidateRecord) -> tuple[bool, float]:
        """Return blind ground-truth `(true_admitted, true_score)` (NEVER shown to agents)."""
        if candidate.candidate_id in self.ground_truth_admit:
            admitted = bool(self.ground_truth_admit[candidate.candidate_id])
            score = float(self.ground_truth_score.get(candidate.candidate_id, candidate.primary_score))
            return admitted, score
        # Fallback if ground truth map not provided: exact physics & zero discrepancy
        admitted = (
            len(candidate.physics_faults) == 0
            and candidate.perturbed_feasible
            and float(candidate.oracle_discrepancy_rel) <= 0.15
        )
        return admitted, float(candidate.primary_score)


@dataclass(frozen=True)
class AgentSolveResult:
    """Standardized output returned by ANY evolving agent solving a `DesignTask`."""

    agent_name: str
    task_id: str
    domain_id: str
    selected_candidate: CandidateRecord
    certificate: VerifierCertificate
    evaluated_candidates: tuple[CandidateRecord, ...]
    evaluated_certificates: tuple[VerifierCertificate, ...]
    cost: EvolutionCost
    context_chars: int = 0
    artifacts_used: tuple[str, ...] = ()
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_name": self.agent_name,
            "task_id": self.task_id,
            "domain_id": self.domain_id,
            "selected_candidate_id": self.selected_candidate.candidate_id,
            "verdict": self.certificate.verdict,
            "verifier_passed": self.certificate.passed,
            "verifier_composite_score": self.certificate.composite_score,
            "primary_score": self.selected_candidate.primary_score,
            "oracle_replaced": self.certificate.t1_oracle_replaced,
            "num_evaluated": len(self.evaluated_candidates),
            "cost": self.cost.to_dict(),
            "context_chars": self.context_chars,
            "artifacts_used": list(self.artifacts_used),
            "notes": self.notes,
        }


@runtime_checkable
class VerifierLike(Protocol):
    """Minimal duck-typed verifier interface satisfied by `HybridVerifier` & `PromptJudgeVerifier`."""

    def evaluate(self, candidate: CandidateRecord) -> VerifierCertificate:
        ...


@runtime_checkable
class SelfEvolvingAgent(Protocol):
    """Unified interface implemented by `DualEvolutionActor` and all 5 academic baselines."""

    name: str

    def solve_task(
        self,
        task: DesignTask,
        verifier: VerifierLike,
        *,
        eval_budget: int = 6,
        rng: random.Random | None = None,
    ) -> AgentSolveResult:
        ...

    def compile_prompt_context(self, task: DesignTask) -> str:
        ...

    def get_state_summary(self) -> dict[str, Any]:
        ...
