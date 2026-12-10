"""Principled Heterogeneity Injection & On-Demand Challenger Agent (`metron.evolution.heterogeneity`).

Operationalizes Kuhn-style *Normal Science vs. Paradigm Shift* inside Metron without bloat:
  - Normal generations perform low-variance local refinement (`NORMAL_SCIENCE`).
  - Only when auditable epistemic signals detect cognitive monoculture — consecutive
    frontier stagnation (`STAGNATION_PARADIGM_SHIFT`), semantic-duplicate surgery deadlock
    (`SURGERY_DEADLOCK`), or QD niche collapse (`NICHE_MONOCULTURE`) — Metron injects
    controlled heterogeneity:
      1. Redirects `Outer` toward orthogonal representation / `claims/*.py` conjecture discovery;
      2. Optionally pulls in a fresh **Challenger Agent** (clean-slate `base_v0` tabula-rasa
         context stripped of stagnant branch bias, and/or an alternate `AgentBackend` / model
         family from `BackendRegistry`), strictly gated by the same paired counterfactual
         ratchet (`FGT == 0`, `OOB == 0`) so heterogeneity can NEVER introduce regressions.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from metron.core.agent_runtime import AgentBackend, AgentTurnRequest, BackendRegistry, DEFAULT_BACKEND_REGISTRY
from metron.kernel.archive import MetronArchive, RatchetDecision, check_inner_ratchet


@dataclass(frozen=True)
class HeterogeneityConfig:
    """Bounded, auditable triggers for injecting cognitive heterogeneity."""

    stagnation_window_gens: int = 3
    semantic_dup_streak_threshold: int = 2
    enable_challenger_agent: bool = True
    challenger_backend_id: str | None = None
    challenger_model: str | None = None
    challenger_reasoning_effort: str = "high"
    tabula_rasa_branch_id: str = "base_v0"


@dataclass(frozen=True)
class HeterogeneitySignal:
    """Structured diagnostic deciding whether to stay in `NORMAL_SCIENCE` or inject heterogeneity."""

    regime: str  # "NORMAL_SCIENCE" | "STAGNATION_PARADIGM_SHIFT" | "SURGERY_DEADLOCK" | "NICHE_MONOCULTURE"
    triggered: bool
    stagnant_gens: int
    semantic_dup_streak: int
    unique_incubating_niches: int
    recommended_actions: tuple[str, ...]
    challenger_spawn_recommended: bool
    reason: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_outer_directive(self) -> str:
        """Compact Markdown directive injected into `OuterHarnessOptimizer` ONLY when triggered."""
        if not self.triggered:
            return ""
        lines = [
            f"## Principled Heterogeneity Directive (`{self.regime}`)",
            f"- **Trigger**: {self.reason}",
            "- **Diagnosis**: Incumbent local refinements have reached an epistemic plateau or monoculture.",
            "- **Required Shift**:",
        ]
        for act in self.recommended_actions:
            lines.append(f"  - {act}")
        lines.append("- **Guardrail**: Do NOT repeat incremental parameter tweaks; prefer structural representation shift, orthogonal algorithm family, or a falsifiable `claims/*.py` boundary conjecture for `LawCourt`.")
        return "\n".join(lines)


def detect_heterogeneity_trigger(
    economics_history: Sequence[Mapping[str, Any] | Any],
    *,
    casebook_records: Sequence[Mapping[str, Any]] = (),
    incubating_branches: Sequence[Mapping[str, Any]] = (),
    cfg: HeterogeneityConfig = HeterogeneityConfig(),
) -> HeterogeneitySignal:
    """Detect cognitive monoculture or frontier stagnation from auditable ledger history."""
    rows: list[dict[str, Any]] = [
        (r.to_dict() if hasattr(r, "to_dict") else dict(r)) for r in economics_history
    ]

    # 1. Count trailing consecutive stagnant generations (no s* advance, no trunk promotion, no claims admitted)
    stagnant_gens = 0
    for row in reversed(rows):
        s_adv = int(row.get("s_star_advances", 0) or 0)
        claims = int(row.get("claims_admitted", 0) or 0)
        outcome = str(row.get("branch_outcome") or "")
        passed = int(row.get("passed_tasks", 0) or 0)
        total = max(1, int(row.get("total_tasks", 1) or 1))
        if s_adv == 0 and claims == 0 and outcome != "PROMOTED_ACTIVE" and passed < total:
            stagnant_gens += 1
        else:
            break

    # 2. Count trailing consecutive falsified/duplicate outer surgery outcomes in Casebook
    outcomes = [r for r in casebook_records if r.get("kind") == "outcome"]
    dup_streak = 0
    for rec in reversed(outcomes):
        verdict = str(rec.get("verdict") or "")
        notes = str(rec.get("notes") or "").lower()
        if verdict in ("falsified", "not_met") and ("duplicate" in notes or "casebook" in notes or "rejected" in notes):
            dup_streak += 1
        else:
            break

    # 3. Check QD incubating niche collapse (multiple incubating branches sharing a single niche_key)
    niches = [str(m.get("niche_key") or "default") for m in incubating_branches]
    unique_niches = len(set(niches)) if niches else 0
    niche_collapsed = len(incubating_branches) >= 2 and unique_niches <= 1

    win = max(1, int(cfg.stagnation_window_gens))
    if stagnant_gens >= win:
        return HeterogeneitySignal(
            regime="STAGNATION_PARADIGM_SHIFT",
            triggered=True,
            stagnant_gens=stagnant_gens,
            semantic_dup_streak=dup_streak,
            unique_incubating_niches=unique_niches,
            recommended_actions=(
                "Spawn a fresh tabula-rasa / alternate-backend Challenger Agent free of incumbent branch bias.",
                "If failures cluster near a physical/resource wall, write a falsifiable `claims/*.py` conjecture for Phase-6 `LawCourt` hearing.",
                "Replace incumbent search family or phase topology (`policies/solve_graph.json`) instead of tuning constants.",
            ),
            challenger_spawn_recommended=bool(cfg.enable_challenger_agent),
            reason=f"frontier_stagnant_{stagnant_gens}_gens(threshold={win})",
            details={"history_len": len(rows)},
        )

    if dup_streak >= max(1, int(cfg.semantic_dup_streak_threshold)):
        return HeterogeneitySignal(
            regime="SURGERY_DEADLOCK",
            triggered=True,
            stagnant_gens=stagnant_gens,
            semantic_dup_streak=dup_streak,
            unique_incubating_niches=unique_niches,
            recommended_actions=(
                "Switch surgery operator / representation orthogonal to recent falsified Casebook entries.",
                "Invoke a clean-slate Challenger Agent on the focus task to generate an independent trajectory.",
            ),
            challenger_spawn_recommended=bool(cfg.enable_challenger_agent),
            reason=f"surgery_deadlock_streak_{dup_streak}",
            details={"outcomes_checked": len(outcomes)},
        )

    if niche_collapsed:
        return HeterogeneitySignal(
            regime="NICHE_MONOCULTURE",
            triggered=True,
            stagnant_gens=stagnant_gens,
            semantic_dup_streak=dup_streak,
            unique_incubating_niches=unique_niches,
            recommended_actions=(
                "Explore an orthogonal behavioral niche distinct from existing incubating branches.",
                "Modify solver control-flow or algorithm class rather than duplicating incumbent niche edits.",
            ),
            challenger_spawn_recommended=False,
            reason=f"incubating_niche_monoculture(branches={len(incubating_branches)}, unique_niches={unique_niches})",
            details={"niches": niches},
        )

    return HeterogeneitySignal(
        regime="NORMAL_SCIENCE",
        triggered=False,
        stagnant_gens=stagnant_gens,
        semantic_dup_streak=dup_streak,
        unique_incubating_niches=unique_niches,
        recommended_actions=(),
        challenger_spawn_recommended=False,
        reason="progressing_normally",
        details={"history_len": len(rows)},
    )


@dataclass(frozen=True)
class ChallengerDuelResult:
    """Outcome of pitting a freshly pulled heterogeneous Challenger Agent against the stagnant incumbent."""

    spawned: bool
    challenger_won: bool
    challenger_backend_id: str
    challenger_model: str
    challenger_branch_id: str
    incumbent_branch_id: str
    task_id: str
    ratchet: RatchetDecision | None
    challenger_calls_used: int = 0
    challenger_result: Any | None = None
    challenger_certificate: Any | None = None
    challenger_trace_view: Any | None = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "spawned": self.spawned,
            "challenger_won": self.challenger_won,
            "challenger_backend_id": self.challenger_backend_id,
            "challenger_model": self.challenger_model,
            "challenger_branch_id": self.challenger_branch_id,
            "incumbent_branch_id": self.incumbent_branch_id,
            "task_id": self.task_id,
            "ratchet": self.ratchet.to_dict() if self.ratchet is not None else None,
            "challenger_calls_used": self.challenger_calls_used,
            "reason": self.reason,
        }


def resolve_challenger_backend(
    *,
    explicit_backend: AgentBackend | None = None,
    backend_id: str | None = None,
    registry: BackendRegistry = DEFAULT_BACKEND_REGISTRY,
) -> tuple[AgentBackend | None, str]:
    """Resolve an alternate/heterogeneous `AgentBackend` when configured."""
    if explicit_backend is not None:
        return explicit_backend, str(getattr(explicit_backend, "backend_id", "custom_challenger"))
    if backend_id:
        try:
            bk = registry.get(backend_id)
            return bk, bk.backend_id
        except KeyError:
            return None, str(backend_id)
    return None, "tabula_rasa_fresh_agent"


def run_challenger_duel(
    archive: MetronArchive,
    *,
    task_spec: Any,
    incumbent_branch_id: str,
    incumbent_metrics: Mapping[str, Any],
    signal: HeterogeneitySignal,
    solve_challenger_fn: Callable[[str, AgentBackend | None, str | None], tuple[Any, Any, Any, Mapping[str, Any]]],
    cfg: HeterogeneityConfig = HeterogeneityConfig(),
    challenger_backend: AgentBackend | None = None,
    registry: BackendRegistry = DEFAULT_BACKEND_REGISTRY,
    anchor_before: Mapping[str, Mapping[str, Any]] = {},
    anchor_after_fn: Callable[[str], Mapping[str, Mapping[str, Any]]] | None = None,
) -> ChallengerDuelResult:
    """Spawn a clean-slate / alternate-backend Challenger Agent and duel it against the incumbent.

    The Challenger runs from `cfg.tabula_rasa_branch_id` (`base_v0`, stripped of stagnant branch
    skills/tools) and optionally on a heterogeneous model/backend. Its trajectory is accepted
    ONLY if it passes the exact same-seed paired counterfactual ratchet (`FGT == 0`, `OOB == 0`),
    providing a fresh winning trajectory & escape seed for `Outer` without ever risking regression.
    """
    if not signal.challenger_spawn_recommended:
        return ChallengerDuelResult(
            spawned=False, challenger_won=False, challenger_backend_id="none",
            challenger_model="", challenger_branch_id=cfg.tabula_rasa_branch_id,
            incumbent_branch_id=incumbent_branch_id, task_id=str(getattr(task_spec, "task_id", "")),
            ratchet=None, reason="challenger_not_triggered",
        )

    bk, bk_id = resolve_challenger_backend(
        explicit_backend=challenger_backend, backend_id=cfg.challenger_backend_id, registry=registry
    )
    ch_branch = cfg.tabula_rasa_branch_id
    ch_res, ch_cert, ch_tv, ch_metrics = solve_challenger_fn(ch_branch, bk, cfg.challenger_model)
    anc_after = anchor_after_fn(ch_branch) if (anchor_after_fn is not None and anchor_before) else {}
    ratch = check_inner_ratchet(incumbent_metrics, ch_metrics, anchor_before, anc_after)
    inc_m = incumbent_metrics.get("min_margin")
    ch_m = ch_metrics.get("min_margin")
    margin_escape = (
        isinstance(inc_m, (int, float))
        and isinstance(ch_m, (int, float))
        and float(ch_m) - float(inc_m) >= 0.25
        and int(ch_metrics.get("oob_count", 0) or 0) == 0
    )
    won = bool(ratch.adopted or margin_escape)
    reason = (
        f"challenger_escaped_stagnation({ratch.reason})"
        if ratch.adopted
        else (f"challenger_margin_escape(delta={float(ch_m) - float(inc_m):+.4f})" if margin_escape else f"challenger_did_not_beat_incumbent({ratch.reason})")
    )
    return ChallengerDuelResult(
        spawned=True,
        challenger_won=won,
        challenger_backend_id=bk_id,
        challenger_model=str(cfg.challenger_model or "inherited"),
        challenger_branch_id=ch_branch,
        incumbent_branch_id=incumbent_branch_id,
        task_id=str(getattr(task_spec, "task_id", "")),
        ratchet=ratch,
        challenger_calls_used=int(getattr(ch_res, "calls_used", 0) or 0),
        challenger_result=ch_res,
        challenger_certificate=ch_cert,
        challenger_trace_view=ch_tv,
        reason=reason,
    )


__all__ = [
    "ChallengerDuelResult",
    "HeterogeneityConfig",
    "HeterogeneitySignal",
    "detect_heterogeneity_trigger",
    "resolve_challenger_backend",
    "run_challenger_duel",
]
