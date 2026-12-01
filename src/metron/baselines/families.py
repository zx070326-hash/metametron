"""Unified facade for the 5 Academic Self-Evolving Agent Baselines + Cold-Start + Prompt-Judge.

Re-exports all modular baseline families implemented in:
  - `common.py`               (`ColdStartBaseline`, `BaselineEvolutionTrace`, `SelfEvolvingBaseline`)
  - `memory_baseline.py`      (`MemoryEvolvingBaseline`      — Reflexion / ExpeL / A-MEM)
  - `skill_baseline.py`       (`SkillEvolvingBaseline`       — Voyager / AWM / SkillWeaver)
  - `tool_baseline.py`        (`ToolEvolvingBaseline`        — CREATOR / ToolMaker / LATM)
  - `decomp_baseline.py`      (`DecompEvolvingBaseline`      — ADaPT / Plan-and-Solve)
  - `orchestrate_baseline.py` (`OrchestrateEvolvingBaseline` — ADAS / AFlow / MaAS)
  - `prompt_judge.py`         (`PromptJudgeVerifier`         — Abl-PromptV Judge)
"""

from __future__ import annotations

from metron.baselines.common import (
    BaselineEvolutionTrace,
    BaselineFamily,
    ColdStartBaseline,
    SelfEvolvingBaseline,
)
from metron.baselines.decomp_baseline import DecompEvolvingBaseline
from metron.baselines.memory_baseline import MemoryEvolvingBaseline
from metron.baselines.orchestrate_baseline import (
    OrchestrateEvolvingBaseline,
    WorkflowGraph,
    WorkflowNode,
)
from metron.baselines.prompt_judge import PromptJudgeVerifier
from metron.baselines.skill_baseline import SkillEvolvingBaseline
from metron.baselines.tool_baseline import ToolEvolvingBaseline


def build_all_five_baselines() -> dict[BaselineFamily, SelfEvolvingBaseline]:
    """Instantiate all 5 standardized Self-Evolving Agent baseline families."""
    return {
        "memory": MemoryEvolvingBaseline(),
        "skill": SkillEvolvingBaseline(),
        "tool": ToolEvolvingBaseline(),
        "decomp": DecompEvolvingBaseline(),
        "orchestrate": OrchestrateEvolvingBaseline(),
    }


def build_all_baselines() -> dict[BaselineFamily, SelfEvolvingBaseline]:
    """Instantiate B0 Cold-Start plus all 5 Self-Evolving Agent baseline families."""
    return {
        "cold_start": ColdStartBaseline(),
        **build_all_five_baselines(),
    }


__all__ = [
    "BaselineEvolutionTrace",
    "BaselineFamily",
    "ColdStartBaseline",
    "DecompEvolvingBaseline",
    "MemoryEvolvingBaseline",
    "OrchestrateEvolvingBaseline",
    "PromptJudgeVerifier",
    "SelfEvolvingBaseline",
    "SkillEvolvingBaseline",
    "ToolEvolvingBaseline",
    "WorkflowGraph",
    "WorkflowNode",
    "build_all_baselines",
    "build_all_five_baselines",
]
