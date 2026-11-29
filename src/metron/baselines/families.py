"""Standardized 5-Family Self-Evolving Agent Baselines + Prompt-Judge Verifier Ablation.

Provides a unified, budget-fair protocol for comparing our Dual-Evolution
architecture against the 5 canonical static-verifier self-evolving agent families:
  1. `MemoryEvolvingBaseline`      (Reflexion / ExpeL style: episodic text memory)
  2. `SkillEvolvingBaseline`       (Voyager / AWM style: cached task scripts, no recertification)
  3. `ToolEvolvingBaseline`        (CREATOR / ToolMaker style: uncalibrated tools, no envelopes)
  4. `DecompEvolvingBaseline`      (Task decomposition strategy evolution)
  5. `OrchestrateEvolvingBaseline` (ADAS / AFlow style: multi-role workflow graph evolution)

Plus `PromptJudgeVerifier` (Abl-2: naive text-appending judge without T1/T2 compilation
or Consistency Ratchet) for isolating the gain of our 3-Tier Compilable Verifier.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Mapping, Protocol, Sequence, runtime_checkable

from metron.verifier.schema import CandidateRecord, HumanFeedback, VerifierCertificate

BaselineFamily = Literal["memory", "skill", "tool", "decomp", "orchestrate"]


@dataclass(frozen=True)
class BaselineEvolutionTrace:
    family: BaselineFamily
    round_index: int
    items_count: int
    context_chars: int
    stale_assets_detected: int  # Static-verifier baselines do NOT recertify (stays 0)
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@runtime_checkable
class SelfEvolvingBaseline(Protocol):
    family: BaselineFamily

    def observe_and_evolve(
        self,
        *,
        round_index: int,
        certificates: Sequence[VerifierCertificate],
        candidates: Mapping[str, CandidateRecord],
    ) -> BaselineEvolutionTrace:
        ...

    def get_state_summary(self) -> dict[str, Any]:
        ...


class MemoryEvolvingBaseline:
    """B1: Reflexion/ExpeL-style episodic text memory under a static evaluator."""

    family: BaselineFamily = "memory"

    def __init__(self, *, max_entries: int = 50) -> None:
        self.max_entries = int(max_entries)
        self.memories: list[dict[str, Any]] = []

    def observe_and_evolve(
        self,
        *,
        round_index: int,
        certificates: Sequence[VerifierCertificate],
        candidates: Mapping[str, CandidateRecord],
    ) -> BaselineEvolutionTrace:
        added = 0
        for cert in certificates:
            if not cert.passed:
                lesson = (
                    f"[r{round_index}] task={cert.task_id} verdict={cert.verdict}: "
                    f"avoid faults={len(cert.t1_physics_faults)} taste={len(cert.t2_failed_predicates)}"
                )
                self.memories.append({"round": round_index, "task_id": cert.task_id, "text": lesson})
                added += 1
        if len(self.memories) > self.max_entries:
            self.memories = self.memories[-self.max_entries :]
        chars = sum(len(m["text"]) for m in self.memories)
        return BaselineEvolutionTrace(
            family=self.family,
            round_index=round_index,
            items_count=len(self.memories),
            context_chars=chars,
            stale_assets_detected=0,
            summary=f"Appended {added} episodic text memories (total={len(self.memories)}, chars={chars}).",
        )

    def get_state_summary(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "num_memories": len(self.memories),
            "context_chars": sum(len(m["text"]) for m in self.memories),
            "supports_verifier_recertification": False,
        }


class SkillEvolvingBaseline:
    """B2: Voyager/AWM-style cached task skills (retains skills without Verifier-shift audit)."""

    family: BaselineFamily = "skill"

    def __init__(self) -> None:
        self.skills: dict[str, dict[str, Any]] = {}

    def observe_and_evolve(
        self,
        *,
        round_index: int,
        certificates: Sequence[VerifierCertificate],
        candidates: Mapping[str, CandidateRecord],
    ) -> BaselineEvolutionTrace:
        added = 0
        for cert in certificates:
            if cert.passed and cert.candidate_id in candidates:
                cand = candidates[cert.candidate_id]
                sid = f"skill_{cand.domain_id}_{cert.task_id}"
                self.skills[sid] = {
                    "skill_id": sid,
                    "round": round_index,
                    "domain_id": cand.domain_id,
                    "template_descriptors": dict(cand.descriptors),
                    "origin_verifier": cert.verifier_version,
                }
                added += 1
        return BaselineEvolutionTrace(
            family=self.family,
            round_index=round_index,
            items_count=len(self.skills),
            context_chars=sum(len(str(v)) for v in self.skills.values()),
            stale_assets_detected=0,
            summary=f"Cached {added} passing task skills (total={len(self.skills)}; no recertification).",
        )

    def get_state_summary(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "num_skills": len(self.skills),
            "supports_verifier_recertification": False,
        }


class ToolEvolvingBaseline:
    """B3: CREATOR/ToolMaker-style uncalibrated tool forging (no Zone-C trust envelopes)."""

    family: BaselineFamily = "tool"

    def __init__(self) -> None:
        self.tools: dict[str, dict[str, Any]] = {}

    def observe_and_evolve(
        self,
        *,
        round_index: int,
        certificates: Sequence[VerifierCertificate],
        candidates: Mapping[str, CandidateRecord],
    ) -> BaselineEvolutionTrace:
        added = 0
        for cert in certificates:
            if not cert.passed:
                tid = f"uncalibrated_tool_{cert.domain_id}_r{round_index}"
                if tid not in self.tools:
                    self.tools[tid] = {
                        "tool_id": tid,
                        "domain_id": cert.domain_id,
                        "calibrated": False,
                        "envelope_checked": False,
                        "round": round_index,
                    }
                    added += 1
        return BaselineEvolutionTrace(
            family=self.family,
            round_index=round_index,
            items_count=len(self.tools),
            context_chars=sum(len(str(v)) for v in self.tools.values()),
            stale_assets_detected=0,
            summary=f"Forged {added} uncalibrated tools (total={len(self.tools)}; no envelope guard).",
        )

    def get_state_summary(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "num_tools": len(self.tools),
            "envelope_guarded": False,
            "supports_verifier_recertification": False,
        }


class DecompEvolvingBaseline:
    """B4: Task decomposition tree evolution under a static evaluator."""

    family: BaselineFamily = "decomp"

    def __init__(self) -> None:
        self.subtask_templates: list[dict[str, Any]] = [
            {"stage": "analyze_spec", "budget_share": 0.25},
            {"stage": "propose_design", "budget_share": 0.50},
            {"stage": "refine_design", "budget_share": 0.25},
        ]

    def observe_and_evolve(
        self,
        *,
        round_index: int,
        certificates: Sequence[VerifierCertificate],
        candidates: Mapping[str, CandidateRecord],
    ) -> BaselineEvolutionTrace:
        failed = [c for c in certificates if not c.passed]
        if failed:
            self.subtask_templates.append(
                {
                    "stage": f"subcheck_r{round_index}_{failed[0].verdict.lower()}",
                    "budget_share": 0.15,
                }
            )
        return BaselineEvolutionTrace(
            family=self.family,
            round_index=round_index,
            items_count=len(self.subtask_templates),
            context_chars=sum(len(str(s)) for s in self.subtask_templates),
            stale_assets_detected=0,
            summary=f"Decomposition graph now has {len(self.subtask_templates)} stages (static evaluator).",
        )

    def get_state_summary(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "num_stages": len(self.subtask_templates),
            "supports_verifier_recertification": False,
        }


class OrchestrateEvolvingBaseline:
    """B5: ADAS/AFlow-style multi-role workflow graph evolution under a static evaluator."""

    family: BaselineFamily = "orchestrate"

    def __init__(self) -> None:
        self.workflow_edges: list[tuple[str, str]] = [
            ("planner", "solver"),
            ("solver", "reviewer"),
        ]

    def observe_and_evolve(
        self,
        *,
        round_index: int,
        certificates: Sequence[VerifierCertificate],
        candidates: Mapping[str, CandidateRecord],
    ) -> BaselineEvolutionTrace:
        failed = [c for c in certificates if not c.passed]
        if failed:
            new_role = f"specialist_r{round_index}"
            self.workflow_edges.append(("solver", new_role))
            self.workflow_edges.append((new_role, "reviewer"))
        return BaselineEvolutionTrace(
            family=self.family,
            round_index=round_index,
            items_count=len(self.workflow_edges),
            context_chars=sum(len(str(e)) for e in self.workflow_edges),
            stale_assets_detected=0,
            summary=f"Orchestration graph evolved to {len(self.workflow_edges)} role edges (static V0).",
        )

    def get_state_summary(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "num_edges": len(self.workflow_edges),
            "supports_verifier_recertification": False,
        }


class PromptJudgeVerifier:
    """Abl-2 Baseline: Naive text-only Judge that appends human comments into a prompt buffer.

    Contrasts directly against `HybridVerifier` (T1/T2/T3): cannot compile hard
    executable predicates, cannot enforce numerical trust envelopes, and relies
    on brittle keyword/prose matching.
    """

    def __init__(self) -> None:
        self.prompt_notes: list[str] = []

    def ingest_feedback(self, feedbacks: Sequence[HumanFeedback]) -> None:
        for fb in feedbacks:
            if not fb.is_held_out_eval and fb.rationale.strip():
                self.prompt_notes.append(fb.rationale.strip())

    def evaluate_naive(self, candidate: CandidateRecord) -> dict[str, Any]:
        """Heuristic text-only judge simulation (misses unparsed numeric limits & T1 envelopes)."""
        prompt_blob = " ".join(self.prompt_notes).lower()
        # Naive prose check only catches literal banned substrings in candidate metadata/descriptors
        desc_blob = str(candidate.descriptors).lower()
        flagged = False
        if "exotic" in prompt_blob and "exotic" in desc_blob:
            flagged = True
        return {
            "passed": (not flagged) and (len(candidate.physics_faults) == 0),
            "prompt_chars": len(prompt_blob),
            "oracle_replaced": False,
            "note": "Prompt-only judge has no compiled T2 predicates or T1 trust envelopes.",
        }


def build_all_five_baselines() -> dict[BaselineFamily, SelfEvolvingBaseline]:
    """Instantiate all 5 standardized Self-Evolving Agent baseline families."""
    return {
        "memory": MemoryEvolvingBaseline(),
        "skill": SkillEvolvingBaseline(),
        "tool": ToolEvolvingBaseline(),
        "decomp": DecompEvolvingBaseline(),
        "orchestrate": OrchestrateEvolvingBaseline(),
    }
