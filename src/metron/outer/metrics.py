"""2026 Long-Horizon Continual Metrics & Regression Budget enforcement.

Computes:
  - avg_pass_rate, avg_primary_score
  - pass_forgetting_fgt, score_forgetting_fgt (FGT)
  - bwt_score, bwt_cost_reduction (Backward Transfer)
  - fwt_score, fwt_pass_gain (Forward Transfer vs cold-start baseline)
  - cumulative_cost, cumulative_cpg (Cumulative Cost-Performance Gain including all
    episode, forge/qualification, and meta-evolution tokens/calls)
  - regression_budget_passed, regression_violations
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

from metron.outer.protocol import EpisodeCost, EpisodeOutcome


def oriented_score(outcome: EpisodeOutcome) -> float:
    """Return signed score where higher is ALWAYS better."""
    val = float(outcome.primary_score)
    return val if outcome.higher_is_better else -val


def cost_units(cost: EpisodeCost) -> float:
    """Convert an EpisodeCost into a strictly positive scalar cost denominator.

    Explicitly bills every component: direct oracle calls, forge/qualification calls,
    input/output tokens, meta-evolver tokens, and compute seconds.
    """
    return (
        float(cost.total_oracle_calls)
        + float(cost.total_tokens) / 1000.0
        + float(cost.compute_sec)
    )


@dataclass(frozen=True)
class RegressionBudget:
    max_pass_forgetting: float = 0.0
    max_score_forgetting: float = 0.02
    require_non_negative_bwt: bool = False


@dataclass(frozen=True)
class LongHorizonMetrics:
    avg_pass_rate: float
    avg_primary_score: float
    pass_forgetting_fgt: float
    score_forgetting_fgt: float
    bwt_score: float
    bwt_cost_reduction: float
    fwt_score: float
    fwt_pass_gain: float
    cumulative_cost: EpisodeCost
    cumulative_cpg: float
    regression_budget_passed: bool
    regression_violations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["cumulative_cost"] = self.cumulative_cost.to_dict()
        return d

    @classmethod
    def compute(
        cls,
        eval_matrix: Sequence[Mapping[str, EpisodeOutcome]],
        *,
        cold_start_outcomes: Mapping[str, EpisodeOutcome] | None = None,
        regression_budget: RegressionBudget | None = None,
        extra_costs: Sequence[EpisodeCost] = (),
    ) -> LongHorizonMetrics:
        return compute_long_horizon_metrics(
            eval_matrix,
            cold_start_outcomes=cold_start_outcomes,
            regression_budget=regression_budget,
            extra_costs=extra_costs,
        )


def compute_long_horizon_metrics(
    eval_matrix: Sequence[Mapping[str, EpisodeOutcome]],
    *,
    cold_start_outcomes: Mapping[str, EpisodeOutcome] | None = None,
    regression_budget: RegressionBudget | None = None,
    extra_costs: Sequence[EpisodeCost] = (),
) -> LongHorizonMetrics:
    """Compute FGT, BWT, FWT, Cumulative Cost & CPG, and Regression Budget checks."""
    budget = regression_budget if regression_budget is not None else RegressionBudget()

    cum_cost = EpisodeCost()
    for row in eval_matrix:
        for outcome in row.values():
            cum_cost = cum_cost + outcome.cost
    for ec in extra_costs:
        cum_cost = cum_cost + ec

    if not eval_matrix:
        return LongHorizonMetrics(
            avg_pass_rate=0.0,
            avg_primary_score=0.0,
            pass_forgetting_fgt=0.0,
            score_forgetting_fgt=0.0,
            bwt_score=0.0,
            bwt_cost_reduction=0.0,
            fwt_score=0.0,
            fwt_pass_gain=0.0,
            cumulative_cost=cum_cost,
            cumulative_cpg=0.0,
            regression_budget_passed=True,
            regression_violations=[],
        )

    n_steps = len(eval_matrix)
    last_idx = n_steps - 1

    # Gather first-seen outcomes, prior history (< last_idx), and final outcomes
    first_step: dict[str, int] = {}
    first_outcome: dict[str, EpisodeOutcome] = {}
    prior_outcomes: dict[str, list[EpisodeOutcome]] = {}
    latest_outcome: dict[str, EpisodeOutcome] = {}
    non_finite_violations: list[str] = []

    for step_idx, row in enumerate(eval_matrix):
        for tid, outcome in row.items():
            if not math.isfinite(float(outcome.primary_score)):
                non_finite_violations.append(
                    f"non_finite_primary_score:step={step_idx},task={tid},value={outcome.primary_score}"
                )
            if tid not in first_step:
                first_step[tid] = step_idx
                first_outcome[tid] = outcome
            if step_idx < last_idx:
                prior_outcomes.setdefault(tid, []).append(outcome)
            latest_outcome[tid] = outcome

    if cold_start_outcomes:
        for tid, outcome in cold_start_outcomes.items():
            if not math.isfinite(float(outcome.primary_score)):
                non_finite_violations.append(
                    f"non_finite_cold_start_score:task={tid},value={outcome.primary_score}"
                )

    final_row = eval_matrix[last_idx]
    eval_final = dict(final_row) if final_row else dict(latest_outcome)

    if eval_final:
        avg_pass_rate = sum(1.0 if o.passed else 0.0 for o in eval_final.values()) / len(
            eval_final
        )
        avg_primary_score = sum(float(o.primary_score) for o in eval_final.values()) / len(
            eval_final
        )
    else:
        avg_pass_rate = 0.0
        avg_primary_score = 0.0

    # 1. Pass Forgetting (FGT on exact pass rate across previously solved tasks)
    solved_prior_tasks = [
        tid
        for tid in eval_final
        if prior_outcomes.get(tid) and any(o.passed for o in prior_outcomes[tid])
    ]
    if solved_prior_tasks:
        pass_fgt_sum = 0.0
        for tid in solved_prior_tasks:
            max_prior_pass = max(1.0 if o.passed else 0.0 for o in prior_outcomes[tid])
            final_pass = 1.0 if eval_final[tid].passed else 0.0
            pass_fgt_sum += max(0.0, max_prior_pass - final_pass)
        pass_forgetting_fgt = pass_fgt_sum / len(solved_prior_tasks)
    else:
        pass_forgetting_fgt = 0.0

    # 2. Score Forgetting (FGT on primary score respecting higher_is_better; NaN/Inf = infinite forgetting)
    prior_and_final_tasks = [tid for tid in eval_final if prior_outcomes.get(tid)]
    if prior_and_final_tasks:
        score_fgt_sum = 0.0
        has_non_finite_final = False
        for tid in prior_and_final_tasks:
            final_s = oriented_score(eval_final[tid])
            if not math.isfinite(final_s):
                has_non_finite_final = True
                break
            finite_priors = [
                oriented_score(o)
                for o in prior_outcomes[tid]
                if math.isfinite(float(o.primary_score))
            ]
            if not finite_priors:
                continue
            max_prior_s = max(finite_priors)
            score_fgt_sum += max(0.0, max_prior_s - final_s)
        score_forgetting_fgt = (
            float("inf")
            if has_non_finite_final
            else (score_fgt_sum / len(prior_and_final_tasks))
        )
    else:
        score_forgetting_fgt = 0.0

    # 3. Backward Transfer (BWT on earlier tasks j < T re-evaluated under H_T)
    earlier_tasks = [
        tid for tid in eval_final if tid in first_step and first_step[tid] < last_idx
    ]
    if earlier_tasks:
        bwt_score = sum(
            oriented_score(eval_final[tid]) - oriented_score(first_outcome[tid])
            for tid in earlier_tasks
        ) / len(earlier_tasks)

        oracle_ratios = [
            (
                first_outcome[tid].cost.total_oracle_calls
                - eval_final[tid].cost.total_oracle_calls
            )
            / float(first_outcome[tid].cost.total_oracle_calls)
            for tid in earlier_tasks
            if first_outcome[tid].cost.total_oracle_calls > 0
        ]
        if oracle_ratios:
            bwt_cost_reduction = sum(oracle_ratios) / len(oracle_ratios)
        else:
            token_ratios = [
                (
                    first_outcome[tid].cost.total_tokens
                    - eval_final[tid].cost.total_tokens
                )
                / float(first_outcome[tid].cost.total_tokens)
                for tid in earlier_tasks
                if first_outcome[tid].cost.total_tokens > 0
            ]
            if token_ratios:
                bwt_cost_reduction = sum(token_ratios) / len(token_ratios)
            else:
                comp_ratios = [
                    (
                        first_outcome[tid].cost.compute_sec
                        - eval_final[tid].cost.compute_sec
                    )
                    / float(first_outcome[tid].cost.compute_sec)
                    for tid in earlier_tasks
                    if first_outcome[tid].cost.compute_sec > 0.0
                ]
                bwt_cost_reduction = (
                    sum(comp_ratios) / len(comp_ratios) if comp_ratios else 0.0
                )
    else:
        bwt_score = 0.0
        bwt_cost_reduction = 0.0

    # 4. Forward Transfer (FWT vs cold-start baseline on unseen tasks under evolved bundles)
    if cold_start_outcomes:
        fwt_tasks = [
            tid
            for tid, cold in cold_start_outcomes.items()
            if tid in first_outcome and first_outcome[tid].bundle_digest != cold.bundle_digest
        ]
        if not fwt_tasks and n_steps > 1:
            fwt_tasks = [
                tid
                for tid in cold_start_outcomes
                if tid in first_step and first_step[tid] > 0
            ]
        if fwt_tasks:
            fwt_score = sum(
                oriented_score(first_outcome[tid]) - oriented_score(cold_start_outcomes[tid])
                for tid in fwt_tasks
            ) / len(fwt_tasks)
            fwt_pass_gain = sum(
                (1.0 if first_outcome[tid].passed else 0.0)
                - (1.0 if cold_start_outcomes[tid].passed else 0.0)
                for tid in fwt_tasks
            ) / len(fwt_tasks)
        else:
            fwt_score = 0.0
            fwt_pass_gain = 0.0
    else:
        fwt_score = 0.0
        fwt_pass_gain = 0.0

    # 5. Cumulative Cost-Performance Gain (CPG) accounting for ALL cumulative costs
    if cold_start_outcomes:
        shared = [tid for tid in eval_final if tid in cold_start_outcomes]
        total_perf_gain = sum(
            oriented_score(eval_final[tid]) - oriented_score(cold_start_outcomes[tid])
            for tid in shared
        )
        cold_units = sum(cost_units(cold_start_outcomes[tid].cost) for tid in shared)
    else:
        shared = list(eval_final.keys())
        total_perf_gain = sum(
            oriented_score(eval_final[tid]) - oriented_score(first_outcome[tid])
            for tid in shared
            if tid in first_outcome
        )
        cold_units = sum(
            cost_units(first_outcome[tid].cost) for tid in shared if tid in first_outcome
        )

    cum_units = cost_units(cum_cost)
    denom = 1.0 + cum_units
    if abs(total_perf_gain) > 1e-12:
        cumulative_cpg = total_perf_gain / denom
    elif cold_start_outcomes:
        # Zero score change: CPG is positive only if net cost dropped below cold start
        cumulative_cpg = (cold_units - cum_units) / denom
    else:
        extra_units = sum(cost_units(ec) for ec in extra_costs)
        cumulative_cpg = -extra_units / denom if extra_units > 0.0 else 0.0

    # 6. Regression Budget check
    violations: list[str] = list(non_finite_violations)
    if (not math.isfinite(pass_forgetting_fgt)) or (
        pass_forgetting_fgt > budget.max_pass_forgetting + 1e-12
    ):
        violations.append(
            f"pass_forgetting_fgt={pass_forgetting_fgt:.4f} > "
            f"max_pass_forgetting={budget.max_pass_forgetting:.4f}"
        )
    if (not math.isfinite(score_forgetting_fgt)) or (
        score_forgetting_fgt > budget.max_score_forgetting + 1e-12
    ):
        violations.append(
            f"score_forgetting_fgt={score_forgetting_fgt:.4f} > "
            f"max_score_forgetting={budget.max_score_forgetting:.4f}"
        )
    if budget.require_non_negative_bwt and (
        (not math.isfinite(bwt_score)) or bwt_score < -1e-12
    ):
        violations.append(
            f"bwt_score={bwt_score:.4f} < 0.0 (require_non_negative_bwt=True)"
        )

    return LongHorizonMetrics(
        avg_pass_rate=avg_pass_rate,
        avg_primary_score=avg_primary_score,
        pass_forgetting_fgt=pass_forgetting_fgt,
        score_forgetting_fgt=score_forgetting_fgt,
        bwt_score=bwt_score,
        bwt_cost_reduction=bwt_cost_reduction,
        fwt_score=fwt_score,
        fwt_pass_gain=fwt_pass_gain,
        cumulative_cost=cum_cost,
        cumulative_cpg=cumulative_cpg,
        regression_budget_passed=len(violations) == 0,
        regression_violations=violations,
    )


def check_regression_gate(
    base_outcomes: Mapping[str, EpisodeOutcome],
    cand_outcomes: Mapping[str, EpisodeOutcome],
    budget: RegressionBudget,
) -> tuple[bool, list[str], float, float]:
    """Compare candidate vs base on anchor tasks under RegressionBudget.

    Returns (passed, violations, pass_forgetting_fgt, score_forgetting_fgt).
    """
    shared_ids = [tid for tid in base_outcomes if tid in cand_outcomes]
    if not shared_ids:
        return True, [], 0.0, 0.0

    step0 = {tid: base_outcomes[tid] for tid in shared_ids}
    step1 = {tid: cand_outcomes[tid] for tid in shared_ids}
    m = compute_long_horizon_metrics([step0, step1], regression_budget=budget)
    return (
        m.regression_budget_passed,
        list(m.regression_violations),
        m.pass_forgetting_fgt,
        m.score_forgetting_fgt,
    )
