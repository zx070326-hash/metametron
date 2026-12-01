"""Shared protocol, budget-fair evaluation helpers, and Cold-Start floor (`B0`)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import random
import time
from typing import Any, Literal, Mapping, Protocol, Sequence, runtime_checkable

from metron.actor.protocol import (
    AgentSolveResult,
    DesignTask,
    EvolutionCost,
    VerifierLike,
)
from metron.verifier.schema import CandidateRecord, VerifierCertificate

BaselineFamily = Literal["cold_start", "memory", "skill", "tool", "decomp", "orchestrate"]


@dataclass(frozen=True)
class BaselineEvolutionTrace:
    family: BaselineFamily
    round_index: int
    items_count: int
    context_chars: int
    stale_assets_detected: int
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@runtime_checkable
class SelfEvolvingBaseline(Protocol):
    family: BaselineFamily

    def solve_task(
        self,
        task: DesignTask,
        verifier: VerifierLike,
        *,
        eval_budget: int = 6,
        rng: random.Random | None = None,
    ) -> AgentSolveResult:
        ...

    def observe_and_evolve(
        self,
        *,
        round_index: int,
        certificates: Sequence[VerifierCertificate],
        candidates: Mapping[str, CandidateRecord],
    ) -> BaselineEvolutionTrace:
        ...

    def compile_prompt_context(self, task: DesignTask) -> str:
        ...

    def get_state_summary(self) -> dict[str, Any]:
        ...


def numeric_feature_map(cand: CandidateRecord) -> dict[str, float]:
    """Extract all finite numeric descriptors + metrics from a `CandidateRecord`."""
    out: dict[str, float] = {}
    for src in (cand.metrics, cand.descriptors):
        for k, v in src.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                out[str(k)] = float(v)
    return out


def normalized_feature_distance(
    a: Mapping[str, float],
    b: Mapping[str, float],
    scales: Mapping[str, float],
) -> float:
    """Scale-normalized RMS Euclidean distance over shared numeric descriptors."""
    keys = sorted(set(a.keys()) & set(b.keys()))
    if not keys:
        return 1.0
    sq = 0.0
    for k in keys:
        sc = max(float(scales.get(k, 1.0)), 1e-6)
        diff = (float(a[k]) - float(b[k])) / sc
        sq += diff * diff
    return math.sqrt(sq / float(len(keys)))


def compute_pool_scales(candidates: Sequence[CandidateRecord]) -> dict[str, float]:
    """Compute robust per-feature scale denominators across a candidate pool."""
    bounds: dict[str, list[float]] = {}
    for c in candidates:
        for k, v in numeric_feature_map(c).items():
            if k not in bounds:
                bounds[k] = [v, v]
            else:
                bounds[k][0] = min(bounds[k][0], v)
                bounds[k][1] = max(bounds[k][1], v)
    return {k: max(hi - lo, abs(hi), abs(lo), 1.0) for k, (lo, hi) in bounds.items()}


def evaluate_selected_candidates(
    *,
    agent_name: str,
    task: DesignTask,
    verifier: VerifierLike,
    selected_pool: Sequence[CandidateRecord],
    eval_budget: int,
    t0: float,
    context_chars: int = 0,
    surrogate_evals: int = 0,
    artifacts_used: Sequence[str] = (),
    notes: str = "",
) -> AgentSolveResult:
    """Budget-enforcing common evaluation harness shared by ALL baselines."""
    budget = max(1, int(eval_budget))
    to_eval = list(selected_pool)[:budget]
    if not to_eval:
        raise ValueError(f"Agent {agent_name!r} selected zero candidates for task {task.task_id!r}.")

    eval_cands: list[CandidateRecord] = []
    eval_certs: list[VerifierCertificate] = []
    exact_calls = 0
    verifier_evals = 0
    llm_tokens = 0

    for cand in to_eval:
        cert = verifier.evaluate(cand)
        verifier_evals += 1
        llm_tokens += int(getattr(verifier, "last_prompt_tokens", 0) or 0)
        eff_cand = cand
        eff_cert = cert
        if cert.verdict == "ESCALATE_TO_ORACLE":
            exact_calls += 1
            if task.exact_oracle_fn is not None:
                eff_cand = task.exact_oracle_fn(cand)
                eff_cert = verifier.evaluate(eff_cand)
                verifier_evals += 1
                llm_tokens += int(getattr(verifier, "last_prompt_tokens", 0) or 0)
        elif cand.oracle_fidelity_tier not in ("surrogate", "low_fidelity"):
            exact_calls += 1
        eval_cands.append(eff_cand)
        eval_certs.append(eff_cert)

    best_idx = max(
        range(len(eval_certs)),
        key=lambda i: (eval_certs[i].passed, eval_certs[i].composite_score, -i),
    )
    cost = EvolutionCost(
        exact_oracle_calls=exact_calls,
        surrogate_evals=surrogate_evals,
        verifier_evals=verifier_evals,
        llm_tokens=llm_tokens,
        wall_sec=round(time.perf_counter() - t0, 6),
    )
    return AgentSolveResult(
        agent_name=agent_name,
        task_id=task.task_id,
        domain_id=task.domain_id,
        selected_candidate=eval_cands[best_idx],
        certificate=eval_certs[best_idx],
        evaluated_candidates=tuple(eval_cands),
        evaluated_certificates=tuple(eval_certs),
        cost=cost,
        context_chars=context_chars,
        artifacts_used=tuple(dict.fromkeys(artifacts_used)),
        notes=notes,
    )


class ColdStartBaseline:
    """B0: Zero-evolution cold-start baseline under static V_0 (performance floor)."""

    family: BaselineFamily = "cold_start"
    name: str = "B0_cold_start"

    def solve_task(
        self,
        task: DesignTask,
        verifier: VerifierLike,
        *,
        eval_budget: int = 6,
        rng: random.Random | None = None,
    ) -> AgentSolveResult:
        t0 = time.perf_counter()
        r = rng if rng is not None else random.Random(0)
        pool = task.available_candidates(n_samples=max(eval_budget * 4, 24), rng=r)
        # Naive cold-start policy: pick highest nominal primary_score (no memory, tools, or taste)
        ordered = sorted(
            pool,
            key=lambda c: (float(c.primary_score), r.uniform(-1e-6, 1e-6)),
            reverse=True,
        )
        return evaluate_selected_candidates(
            agent_name=self.name,
            task=task,
            verifier=verifier,
            selected_pool=ordered,
            eval_budget=eval_budget,
            t0=t0,
            context_chars=0,
            notes="cold_start_primary_score_rank",
        )

    def observe_and_evolve(
        self,
        *,
        round_index: int,
        certificates: Sequence[VerifierCertificate],
        candidates: Mapping[str, CandidateRecord],
    ) -> BaselineEvolutionTrace:
        return BaselineEvolutionTrace(
            family=self.family,
            round_index=round_index,
            items_count=0,
            context_chars=0,
            stale_assets_detected=0,
            summary="Cold-start baseline performs no evolution.",
        )

    def compile_prompt_context(self, task: DesignTask) -> str:
        return ""

    def get_state_summary(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "supports_verifier_recertification": False,
        }
