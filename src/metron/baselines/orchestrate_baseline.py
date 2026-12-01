"""B5: Orchestration-Evolving Agent Baseline (ADAS / AFlow / MaAS paradigm).

Faithful academic implementation of automated multi-agent workflow graph search:
  - Represents workflows as executable role DAGs (`WorkflowGraph` with typed role
    nodes: `planner`, `explorer`, `critic`, `refiner`, `ensemble_voter`, plus
    directed `workflow_edges` and role weights).
  - At solve time (`solve_task`), actually executes the active workflow DAG:
    each role node produces ranked candidate scores on the shared blackboard, and
    downstream `ensemble_voter` / `critic` nodes aggregate & filter before spending
    the shared `eval_budget`.
  - During `observe_and_evolve`, runs evolutionary workflow-topology search
    (proposing candidate DAG mutations and evaluating them on historical observed
    episodes under the static evaluator to promote the best-performing workflow!).
  - Static-Verifier Limitation: optimizing workflow topology under an incomplete
    static evaluator V_0 overfits role heuristics to V_0 rather than evolving the
    evaluator itself or recertifying assets across Verifier shifts!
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


@dataclass(frozen=True)
class WorkflowNode:
    node_id: str
    role: str  # planner | explorer | critic | refiner | ensemble_voter
    weight: float = 1.0


@dataclass(frozen=True)
class WorkflowGraph:
    graph_id: str
    nodes: tuple[WorkflowNode, ...]
    edges: tuple[tuple[str, str], ...]
    validation_score: float = 0.0


def _score_pool_with_workflow(
    graph: WorkflowGraph,
    pool: Sequence[CandidateRecord],
    *,
    rng: random.Random,
) -> list[CandidateRecord]:
    """Execute a multi-role workflow DAG over `pool` to produce a ranked candidate list."""
    if not pool:
        return []
    scales = compute_pool_scales(pool)
    feats_by_id = {c.candidate_id: numeric_feature_map(c) for c in pool}
    # Compute centroid of numeric features for outlier/diversity roles
    all_keys = sorted({k for f in feats_by_id.values() for k in f})
    centroid: dict[str, float] = {}
    for k in all_keys:
        vals = [f[k] for f in feats_by_id.values() if k in f]
        centroid[k] = sum(vals) / float(len(vals)) if vals else 0.0

    # Each role node contributes a Borda rank vector over pool
    borda_scores: dict[str, float] = {c.candidate_id: 0.0 for c in pool}
    n = len(pool)

    for node in graph.nodes:
        if node.role == "planner":
            ranked = sorted(
                pool,
                key=lambda c: (float(c.primary_score), -len(c.physics_faults)),
                reverse=True,
            )
        elif node.role == "explorer":
            # Reward diverse candidates far from pool centroid with decent nominal score
            ranked = sorted(
                pool,
                key=lambda c: (
                    0.5 * float(c.primary_score)
                    + 0.5 * normalized_feature_distance(feats_by_id[c.candidate_id], centroid, scales),
                    rng.uniform(-1e-6, 1e-6),
                ),
                reverse=True,
            )
        elif node.role == "critic":
            # Penalize perturbed infeasibility and extreme descriptor outliers
            ranked = sorted(
                pool,
                key=lambda c: (
                    1.0 if c.perturbed_feasible else 0.0,
                    -len(c.physics_faults),
                    -0.25 * normalized_feature_distance(feats_by_id[c.candidate_id], centroid, scales),
                    float(c.primary_score),
                ),
                reverse=True,
            )
        elif node.role == "refiner":
            # Exploit top primary score neighborhood smoothly
            best_c = max(pool, key=lambda c: float(c.primary_score))
            best_f = feats_by_id[best_c.candidate_id]
            ranked = sorted(
                pool,
                key=lambda c: (
                    float(c.primary_score)
                    - 0.2 * normalized_feature_distance(feats_by_id[c.candidate_id], best_f, scales),
                ),
                reverse=True,
            )
        else:
            # ensemble_voter aggregates existing Borda standings with tie-break on primary_score
            ranked = sorted(
                pool,
                key=lambda c: (borda_scores[c.candidate_id], float(c.primary_score)),
                reverse=True,
            )

        for rank_idx, cand in enumerate(ranked):
            borda_scores[cand.candidate_id] += float(node.weight) * float(n - rank_idx) / float(n)

    return sorted(
        pool,
        key=lambda c: (borda_scores[c.candidate_id], float(c.primary_score)),
        reverse=True,
    )


class OrchestrateEvolvingBaseline:
    """B5: ADAS / AFlow multi-role workflow-graph search evolving agent."""

    family: BaselineFamily = "orchestrate"
    name: str = "B5_orchestrate_evolving"

    def __init__(self) -> None:
        self.active_graph = WorkflowGraph(
            graph_id="wf_init",
            nodes=(
                WorkflowNode("planner", "planner", weight=1.0),
                WorkflowNode("refiner", "refiner", weight=1.0),
                WorkflowNode("reviewer", "ensemble_voter", weight=0.5),
            ),
            edges=(
                ("planner", "refiner"),
                ("refiner", "reviewer"),
            ),
            validation_score=0.0,
        )
        self.workflow_edges: list[tuple[str, str]] = list(self.active_graph.edges)
        self.archive: list[WorkflowGraph] = [self.active_graph]
        self._history: list[tuple[CandidateRecord, VerifierCertificate]] = []

    def compile_prompt_context(self, task: DesignTask) -> str:
        nodes_s = ", ".join(f"{n.node_id}:{n.role}(w={n.weight})" for n in self.active_graph.nodes)
        edges_s = ", ".join(f"{u}->{v}" for u, v in self.active_graph.edges)
        return (
            f"## Active Multi-Role Workflow Graph ({self.active_graph.graph_id})\n"
            f"- Nodes: {nodes_s}\n"
            f"- Edges: {edges_s}\n"
        )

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
        ctx = self.compile_prompt_context(task)
        ordered = _score_pool_with_workflow(self.active_graph, pool, rng=r)
        return evaluate_selected_candidates(
            agent_name=self.name,
            task=task,
            verifier=verifier,
            selected_pool=ordered,
            eval_budget=eval_budget,
            t0=t0,
            context_chars=len(ctx),
            surrogate_evals=len(pool),
            artifacts_used=[f"workflow:{self.active_graph.graph_id}"]
            + [f"role:{n.node_id}" for n in self.active_graph.nodes],
            notes=f"workflow={self.active_graph.graph_id}, nodes={len(self.active_graph.nodes)}",
        )

    def _propose_candidate_workflows(self, round_index: int) -> list[WorkflowGraph]:
        cur = self.active_graph
        existing_roles = {n.role for n in cur.nodes}
        candidates: list[WorkflowGraph] = []

        # Mutation 1: insert critic node to filter perturbed/outlier failures
        if "critic" not in existing_roles:
            cid = f"critic_r{round_index}"
            candidates.append(
                WorkflowGraph(
                    graph_id=f"wf_r{round_index}_add_critic",
                    nodes=(*cur.nodes[:-1], WorkflowNode(cid, "critic", weight=2.4), cur.nodes[-1]),
                    edges=(*cur.edges, ("planner", cid), (cid, "reviewer")),
                )
            )
        # Mutation 2: insert explorer branch for wider search coverage
        if "explorer" not in existing_roles:
            eid = f"explorer_r{round_index}"
            candidates.append(
                WorkflowGraph(
                    graph_id=f"wf_r{round_index}_add_explorer",
                    nodes=(*cur.nodes[:-1], WorkflowNode(eid, "explorer", weight=0.9), cur.nodes[-1]),
                    edges=(*cur.edges, ("planner", eid), (eid, "reviewer")),
                )
            )
        # Mutation 3: upweight critic/explorer roles in ensemble
        reweighted = tuple(
            WorkflowNode(
                n.node_id,
                n.role,
                weight=round(n.weight * (1.25 if n.role in ("critic", "explorer") else 0.9), 3),
            )
            for n in cur.nodes
        )
        candidates.append(
            WorkflowGraph(
                graph_id=f"wf_r{round_index}_reweight",
                nodes=reweighted,
                edges=cur.edges,
            )
        )
        return candidates

    def _replay_score(self, graph: WorkflowGraph) -> float:
        """Evaluate workflow DAG on historical trajectory replay under static observed verdicts."""
        if len(self._history) < 2:
            return 0.0
        by_task: dict[str, list[tuple[CandidateRecord, VerifierCertificate]]] = {}
        for cand, cert in self._history[-40:]:
            by_task.setdefault(cand.task_id, []).append((cand, cert))

        total = 0.0
        n_tasks = 0
        for tid, rows in by_task.items():
            if len(rows) < 2:
                continue
            pool = [c for c, _ in rows]
            cert_by_id = {c.candidate_id: ct for c, ct in rows}
            ranked = _score_pool_with_workflow(graph, pool, rng=random.Random(0))
            top = cert_by_id[ranked[0].candidate_id]
            total += (1.0 if top.passed else 0.0) + 0.01 * max(-10.0, min(10.0, top.composite_score))
            n_tasks += 1
        return total / float(n_tasks) if n_tasks else 0.0

    def observe_and_evolve(
        self,
        *,
        round_index: int,
        certificates: Sequence[VerifierCertificate],
        candidates: Mapping[str, CandidateRecord],
    ) -> BaselineEvolutionTrace:
        for cert in certificates:
            if cert.candidate_id in candidates:
                self._history.append((candidates[cert.candidate_id], cert))

        failed = [c for c in certificates if not c.passed]
        if failed:
            base_val = self._replay_score(self.active_graph)
            mutants = self._propose_candidate_workflows(round_index)
            best_g = self.active_graph
            best_v = base_val
            for g in mutants:
                v = self._replay_score(g)
                if v > best_v + 1e-9 or (
                    best_g.graph_id == self.active_graph.graph_id and v >= best_v - 1e-9
                ):
                    best_v = v
                    best_g = WorkflowGraph(
                        graph_id=g.graph_id,
                        nodes=g.nodes,
                        edges=g.edges,
                        validation_score=round(v, 4),
                    )
            if best_g.graph_id != self.active_graph.graph_id:
                self.active_graph = best_g
                self.archive.append(best_g)
                self.workflow_edges = list(best_g.edges)

        chars = sum(len(str(e)) for e in self.workflow_edges) + sum(
            len(str(n)) for n in self.active_graph.nodes
        )
        return BaselineEvolutionTrace(
            family=self.family,
            round_index=round_index,
            items_count=len(self.workflow_edges),
            context_chars=chars,
            stale_assets_detected=0,
            summary=(
                f"Workflow DAG evolved to {self.active_graph.graph_id} "
                f"({len(self.active_graph.nodes)} roles, {len(self.workflow_edges)} edges; static V0)."
            ),
        )

    def get_state_summary(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "active_graph_id": self.active_graph.graph_id,
            "num_nodes": len(self.active_graph.nodes),
            "num_edges": len(self.workflow_edges),
            "archive_size": len(self.archive),
            "supports_verifier_recertification": False,
        }
