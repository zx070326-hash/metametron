"""B4: Decomposition-Evolving Agent Baseline (ADaPT / Plan-and-Solve paradigm).

Faithful academic implementation under a static evaluator:
  - Maintains an evolving hierarchical task-decomposition plan composed of typed
    sub-stages (`broad_explore`, `diversity_screen`, `local_refine`, `fault_check`)
    with explicit normalized budget shares.
  - At solve time (`solve_task`), executes stages sequentially under the exact
    shared `eval_budget`: earlier stages probe diverse regions of the design space
    and pass the best observed anchor candidate to downstream local refinement stages.
  - When failures occur (`observe_and_evolve`), dynamically adapts stage budget
    allocation and inserts targeted decomposition sub-checks (ADaPT recursive
    expansion) — yet under a static evaluator V_0, decomposition can only adapt
    to V_0's observable verdicts, remaining blind to uncaptured human taste & T1
    multi-fidelity physics gaps!
"""

from __future__ import annotations

import random
import time
from typing import Any, Mapping, Sequence

from metron.actor.protocol import AgentSolveResult, DesignTask, EvolutionCost, VerifierLike
from metron.baselines.common import (
    BaselineEvolutionTrace,
    BaselineFamily,
    compute_pool_scales,
    normalized_feature_distance,
    numeric_feature_map,
)
from metron.verifier.schema import CandidateRecord, VerifierCertificate


class DecompEvolvingBaseline:
    """B4: ADaPT / Plan-and-Solve hierarchical decomposition-evolving agent."""

    family: BaselineFamily = "decomp"
    name: str = "B4_decomp_evolving"

    def __init__(self, *, max_stages: int = 7) -> None:
        self.max_stages = int(max_stages)
        self.subtask_templates: list[dict[str, Any]] = [
            {"stage": "broad_explore", "mode": "diverse", "budget_share": 0.40},
            {"stage": "score_screen", "mode": "greedy", "budget_share": 0.35},
            {"stage": "local_refine", "mode": "local_neighbor", "budget_share": 0.25},
        ]

    def _allocate_stage_budgets(self, eval_budget: int) -> list[tuple[dict[str, Any], int]]:
        budget = max(1, int(eval_budget))
        stages = list(self.subtask_templates)
        total_w = sum(max(0.05, float(s.get("budget_share", 0.2))) for s in stages)
        allocs: list[tuple[dict[str, Any], int]] = []
        used = 0
        for idx, st in enumerate(stages):
            if used >= budget:
                break
            if idx == len(stages) - 1:
                k = budget - used
            else:
                share = max(0.05, float(st.get("budget_share", 0.2))) / total_w
                k = max(1, int(round(share * budget)))
                k = min(k, budget - used)
            if k > 0:
                allocs.append((st, k))
                used += k
        return allocs

    def compile_prompt_context(self, task: DesignTask) -> str:
        lines = ["## Hierarchical Decomposition Plan (ADaPT)"]
        for idx, st in enumerate(self.subtask_templates, start=1):
            lines.append(
                f"{idx}. {st['stage']} (mode={st.get('mode', 'greedy')}, share={st.get('budget_share', 0.2):.2f})"
            )
        return "\n".join(lines)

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
        if not pool:
            raise ValueError(f"DesignTask {task.task_id!r} provided no candidates.")
        scales = compute_pool_scales(pool)
        ctx = self.compile_prompt_context(task)

        allocs = self._allocate_stage_budgets(eval_budget)
        evaluated_ids: set[str] = set()
        eval_cands: list[CandidateRecord] = []
        eval_certs: list[VerifierCertificate] = []
        exact_calls = 0
        verifier_evals = 0
        llm_tokens = 0
        best_idx: int | None = None
        artifacts: list[str] = []

        def _pick_for_mode(mode: str, k: int) -> list[CandidateRecord]:
            rem = [c for c in pool if c.candidate_id not in evaluated_ids]
            if not rem:
                return []
            if mode == "diverse":
                # Greedy farthest-point spread starting from highest primary_score
                chosen: list[CandidateRecord] = []
                first = max(rem, key=lambda c: (float(c.primary_score), r.uniform(-1e-6, 1e-6)))
                chosen.append(first)
                rem_other = [c for c in rem if c.candidate_id != first.candidate_id]
                while len(chosen) < k and rem_other:
                    nxt = max(
                        rem_other,
                        key=lambda c: min(
                            normalized_feature_distance(
                                numeric_feature_map(c), numeric_feature_map(ch), scales
                            )
                            for ch in chosen
                        ),
                    )
                    chosen.append(nxt)
                    rem_other = [c for c in rem_other if c.candidate_id != nxt.candidate_id]
                return chosen
            if mode == "local_neighbor" and best_idx is not None:
                anchor_feats = numeric_feature_map(eval_cands[best_idx])
                rem.sort(
                    key=lambda c: (
                        normalized_feature_distance(numeric_feature_map(c), anchor_feats, scales),
                        -float(c.primary_score),
                    )
                )
                return rem[:k]
            if mode == "robust_screen":
                rem.sort(
                    key=lambda c: (
                        1.0 if c.perturbed_feasible else 0.0,
                        float(c.primary_score),
                    ),
                    reverse=True,
                )
                return rem[:k]
            rem.sort(key=lambda c: (float(c.primary_score), r.uniform(-1e-6, 1e-6)), reverse=True)
            return rem[:k]

        for stage, k in allocs:
            artifacts.append(f"decomp:{stage['stage']}")
            batch = _pick_for_mode(str(stage.get("mode", "greedy")), k)
            for cand in batch:
                evaluated_ids.add(cand.candidate_id)
                cert = verifier.evaluate(cand)
                verifier_evals += 1
                llm_tokens += int(getattr(verifier, "last_prompt_tokens", 0) or 0)
                eff_cand, eff_cert = cand, cert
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
                cur_i = len(eval_certs) - 1
                if best_idx is None or (
                    eval_certs[cur_i].passed,
                    eval_certs[cur_i].composite_score,
                ) > (eval_certs[best_idx].passed, eval_certs[best_idx].composite_score):
                    best_idx = cur_i

        if best_idx is None:
            raise ValueError(f"Agent {self.name!r} selected zero candidates for task {task.task_id!r}.")
        cost = EvolutionCost(
            exact_oracle_calls=exact_calls,
            verifier_evals=verifier_evals,
            llm_tokens=llm_tokens,
            wall_sec=round(time.perf_counter() - t0, 6),
        )
        return AgentSolveResult(
            agent_name=self.name,
            task_id=task.task_id,
            domain_id=task.domain_id,
            selected_candidate=eval_cands[best_idx],
            certificate=eval_certs[best_idx],
            evaluated_candidates=tuple(eval_cands),
            evaluated_certificates=tuple(eval_certs),
            cost=cost,
            context_chars=len(ctx),
            artifacts_used=tuple(dict.fromkeys(artifacts)),
            notes=f"executed_stages={len(allocs)}",
        )

    def observe_and_evolve(
        self,
        *,
        round_index: int,
        certificates: Sequence[VerifierCertificate],
        candidates: Mapping[str, CandidateRecord],
    ) -> BaselineEvolutionTrace:
        failed = [c for c in certificates if not c.passed]
        if failed and len(self.subtask_templates) < self.max_stages:
            dom_verdict = failed[0].verdict.lower()
            mode = "robust_screen" if "t1" in dom_verdict else "diverse"
            new_stage = {
                "stage": f"subcheck_r{round_index}_{dom_verdict}",
                "mode": mode,
                "budget_share": 0.40,
            }
            # Prioritize failure-induced sub-check at the front of the decomposition tree
            # so tight budgets (`eval_budget <= 3`) actually execute the adapted stage!
            self.subtask_templates.insert(0, new_stage)
            # Re-normalize shares cleanly
            tot = sum(float(s["budget_share"]) for s in self.subtask_templates)
            for s in self.subtask_templates:
                s["budget_share"] = round(float(s["budget_share"]) / tot, 4)

        chars = sum(len(str(s)) for s in self.subtask_templates)
        return BaselineEvolutionTrace(
            family=self.family,
            round_index=round_index,
            items_count=len(self.subtask_templates),
            context_chars=chars,
            stale_assets_detected=0,
            summary=(
                f"Decomposition tree evolved to {len(self.subtask_templates)} executable stages "
                "(static evaluator; no verifier-shift recertification)."
            ),
        )

    def get_state_summary(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "num_stages": len(self.subtask_templates),
            "supports_verifier_recertification": False,
        }
