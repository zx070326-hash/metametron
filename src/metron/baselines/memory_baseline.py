"""B1: Memory-Evolving Agent Baseline (Reflexion / ExpeL / A-MEM paradigm).

Faithful academic implementation under a static evaluator:
  - Episodic Reflection Buffer: stores per-episode lessons, descriptor snapshots,
    verdicts, and fault summaries from both passing and failing episodes.
  - ExpeL-Style Semantic Insight Extraction: abstracts contrastive numeric feature
    trends (comparing passing vs failing episodes per domain) with upvote/downvote
    utility counts.
  - Retrieval-Guided Solving (`solve_task`): retrieves top-K relevant memories &
    insights by domain/feature affinity, biases candidate ranking toward past
    passing prototypes and away from past failure clusters, and renders retrieved
    memory context for optional LLM-backed execution.
  - Static-Verifier Limitation (genuine phenomenon): has NO compiled hard T2
    constraints, NO T1 trust envelopes, and NO verifier-shift recertification, so
    accumulated pre-shift memories keep pulling the agent toward obsolete designs
    when human taste or physics requirements evolve!
"""

from __future__ import annotations

from dataclasses import dataclass
import random
import time
from typing import Any, Mapping, Sequence

from metron.actor.protocol import AgentSolveResult, DesignTask, VerifierLike
from metron.baselines.common import (
    BaselineEvolutionTrace,
    BaselineFamily,
    compute_pool_scales,
    evaluate_selected_candidates,
    normalized_feature_distance,
    numeric_feature_map,
)
from metron.verifier.schema import CandidateRecord, VerifierCertificate


@dataclass
class SemanticInsight:
    insight_id: str
    domain_id: str
    feature: str
    direction: float  # +1 prefer higher, -1 prefer lower
    strength: float
    text: str
    upvotes: int = 1


class MemoryEvolvingBaseline:
    """B1: Reflexion / ExpeL episodic + semantic memory evolving agent."""

    family: BaselineFamily = "memory"
    name: str = "B1_memory_evolving"

    def __init__(self, *, max_entries: int = 60, top_k_retrieve: int = 8) -> None:
        self.max_entries = int(max_entries)
        self.top_k_retrieve = int(top_k_retrieve)
        self.memories: list[dict[str, Any]] = []
        self.insights: dict[str, SemanticInsight] = {}

    def _retrieve_domain_memories(self, domain_id: str) -> list[dict[str, Any]]:
        """Balanced Reflexion retrieval keeping BOTH recent passing and recent failing episodes."""
        dom = [m for m in self.memories if m.get("domain_id") in (domain_id, "*")]
        half = max(1, self.top_k_retrieve // 2)
        recent_pass = [m for m in dom if m.get("passed")][-half:]
        recent_fail = [m for m in dom if not m.get("passed")][-half:]
        chosen_ids = {m["id"] for m in (*recent_pass, *recent_fail)}
        rem = [m for m in dom if m["id"] not in chosen_ids]
        extra = max(0, self.top_k_retrieve - len(recent_pass) - len(recent_fail))
        merged = recent_pass + recent_fail + (rem[-extra:] if extra else [])
        return merged[-self.top_k_retrieve :]

    def compile_prompt_context(self, task: DesignTask) -> str:
        retrieved = self._retrieve_domain_memories(task.domain_id)
        dom_insights = [
            ins for ins in self.insights.values() if ins.domain_id in (task.domain_id, "*")
        ]
        lines: list[str] = []
        if dom_insights:
            lines.append("## Retrieved Semantic Insights (ExpeL)")
            for ins in sorted(dom_insights, key=lambda x: -x.upvotes)[:6]:
                lines.append(f"- [votes={ins.upvotes}] {ins.text}")
        if retrieved:
            lines.append("## Retrieved Episodic Reflections (Reflexion)")
            for m in retrieved:
                lines.append(f"- {m['text']}")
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
        scales = compute_pool_scales(pool)
        retrieved = self._retrieve_domain_memories(task.domain_id)
        dom_insights = [
            ins for ins in self.insights.values() if ins.domain_id in (task.domain_id, "*")
        ]
        ctx_text = self.compile_prompt_context(task)

        pass_mems = [m for m in retrieved if m.get("passed")]
        fail_mems = [m for m in retrieved if not m.get("passed")]

        scored: list[tuple[float, float, CandidateRecord]] = []
        artifacts: list[str] = [f"memory:{m['id']}" for m in retrieved]
        artifacts.extend(f"insight:{ins.insight_id}" for ins in dom_insights)

        for cand in pool:
            feats = numeric_feature_map(cand)
            score = float(cand.primary_score)

            # Episodic attraction to past passing exemplars & repulsion from past failures
            if pass_mems:
                best_pass_sim = max(
                    1.0 / (1.0 + normalized_feature_distance(feats, m.get("features") or {}, scales))
                    for m in pass_mems
                )
                score += 0.55 * best_pass_sim
            if fail_mems:
                worst_fail_sim = max(
                    1.0 / (1.0 + normalized_feature_distance(feats, m.get("features") or {}, scales))
                    for m in fail_mems
                )
                score -= 0.70 * worst_fail_sim

            # ExpeL soft directional insight bias (cannot enforce hard numerical thresholds!)
            for ins in dom_insights:
                if ins.feature in feats:
                    sc = max(float(scales.get(ins.feature, 1.0)), 1e-6)
                    score += 0.20 * ins.direction * ins.strength * (feats[ins.feature] / sc)

            scored.append((score, r.uniform(-1e-6, 1e-6), cand))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        ordered = [item[2] for item in scored]
        return evaluate_selected_candidates(
            agent_name=self.name,
            task=task,
            verifier=verifier,
            selected_pool=ordered,
            eval_budget=eval_budget,
            t0=t0,
            context_chars=len(ctx_text),
            artifacts_used=artifacts,
            notes=f"retrieved_memories={len(retrieved)}, insights={len(dom_insights)}",
        )

    def observe_and_evolve(
        self,
        *,
        round_index: int,
        certificates: Sequence[VerifierCertificate],
        candidates: Mapping[str, CandidateRecord],
    ) -> BaselineEvolutionTrace:
        added = 0
        for idx, cert in enumerate(certificates):
            cand = candidates.get(cert.candidate_id)
            feats = numeric_feature_map(cand) if cand is not None else {}
            if cert.passed:
                lesson = (
                    f"[r{round_index}] PASS task={cert.task_id} dom={cert.domain_id} "
                    f"score={cert.composite_score:.3f} feats={feats}"
                )
            else:
                lesson = (
                    f"[r{round_index}] FAIL task={cert.task_id} dom={cert.domain_id} "
                    f"verdict={cert.verdict} faults={len(cert.t1_physics_faults)} "
                    f"taste={len(cert.t2_failed_predicates)} feats={feats}"
                )
            self.memories.append(
                {
                    "id": f"m_r{round_index}_{idx}",
                    "round": round_index,
                    "task_id": cert.task_id,
                    "domain_id": cert.domain_id,
                    "passed": cert.passed,
                    "verdict": cert.verdict,
                    "features": feats,
                    "text": lesson,
                }
            )
            added += 1

        if len(self.memories) > self.max_entries:
            self.memories = self.memories[-self.max_entries :]

        # ExpeL contrastive semantic insight induction across accumulated memories per domain
        by_dom: dict[str, list[dict[str, Any]]] = {}
        for m in self.memories:
            by_dom.setdefault(str(m.get("domain_id", "*")), []).append(m)

        for dom, rows in by_dom.items():
            pos = [r["features"] for r in rows if r["passed"] and r["features"]]
            neg = [r["features"] for r in rows if (not r["passed"]) and r["features"]]
            if not pos or not neg:
                continue
            pos_keys = {k for f in pos for k in f.keys()}
            neg_keys = {k for f in neg for k in f.keys()}
            shared_keys = sorted(pos_keys & neg_keys)
            for fk in shared_keys:
                p_vals = [f[fk] for f in pos if fk in f]
                n_vals = [f[fk] for f in neg if fk in f]
                if not p_vals or not n_vals:
                    continue
                p_mean = sum(p_vals) / float(len(p_vals))
                n_mean = sum(n_vals) / float(len(n_vals))
                denom = max(abs(p_mean), abs(n_mean), 1e-6)
                rel_gap = (p_mean - n_mean) / denom
                if abs(rel_gap) < 0.10:
                    continue
                direction = 1.0 if rel_gap > 0 else -1.0
                iid = f"expel_{dom}_{fk}"
                prev = self.insights.get(iid)
                verb = "higher" if direction > 0 else "lower"
                txt = f"[{dom}] Passing designs tend to have {verb} {fk} (pass_mean={p_mean:.3g} vs fail_mean={n_mean:.3g})."
                self.insights[iid] = SemanticInsight(
                    insight_id=iid,
                    domain_id=dom,
                    feature=fk,
                    direction=direction,
                    strength=min(1.5, abs(rel_gap)),
                    text=txt,
                    upvotes=(prev.upvotes + 1) if prev else 1,
                )

        chars = sum(len(m["text"]) for m in self.memories) + sum(
            len(i.text) for i in self.insights.values()
        )
        return BaselineEvolutionTrace(
            family=self.family,
            round_index=round_index,
            items_count=len(self.memories) + len(self.insights),
            context_chars=chars,
            stale_assets_detected=0,
            summary=(
                f"Stored {added} reflections & {len(self.insights)} ExpeL insights "
                f"(total_memories={len(self.memories)}, chars={chars}; no verifier recertification)."
            ),
        )

    def get_state_summary(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "num_memories": len(self.memories),
            "num_insights": len(self.insights),
            "context_chars": sum(len(m["text"]) for m in self.memories)
            + sum(len(i.text) for i in self.insights.values()),
            "supports_verifier_recertification": False,
        }
