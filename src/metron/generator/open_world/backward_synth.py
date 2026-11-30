"""Backward Witness-First Carving (`y* -> x`) & Iterative Hardness Escalation Synthesizer.

Implements:
  - `classify_difficulty_tier(profile)`: deterministic T1_FOUNDATION -> T4_FRONTIER classifier
  - `BackwardHardnessSynthesizer`: discovers witness `y*` first, carves Pareto targets `J* - delta`,
    runs 5-gate physical audit, probes with `BareLLMProbe` & `PhysicsDifficultyCalibrator`, and
    automatically escalates physics hardness across up to `max_rounds` whenever bare-LLM pass@k
    or random pass rate exceeds target thresholds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from metron.generator.open_world.bare_llm_probe import (
    BareLLMProbe,
    HeuristicBareProber,
    PhysicsDifficultyCalibrator,
)
from metron.generator.open_world.physics_templates import (
    ExternalTaskSynthesizer,
    HardnessConfig,
    SynthesizedDraft,
    synthesize_physics_family,
)
from metron.generator.open_world.schema import (
    TIER_RANK,
    ConceptPrimitive,
    DifficultyTier,
    ObjectiveDifficultyProfile,
    OpenWorldTask,
)
from metron.generator.open_world.verifier_audit import (
    audit_verifier_package,
    run_verifier_single,
)


def classify_difficulty_tier(profile: ObjectiveDifficultyProfile) -> DifficultyTier:
    """Deterministically assign T1-T4 strictly from `ObjectiveDifficultyProfile`."""
    bare = float(profile.bare_llm_pass_at_k)
    rand = float(profile.random_pass_rate)
    gap = float(profile.simple_opt_gap)

    if bare <= 0.0 and rand <= 0.0 and gap > 0.0:
        return DifficultyTier.T4_FRONTIER
    if bare < 0.15 and rand <= 0.02:
        return DifficultyTier.T3_HARD
    if bare < 0.50 and rand < 0.05:
        return DifficultyTier.T2_INTERMEDIATE
    return DifficultyTier.T1_FOUNDATION


def _default_thresholds_for_tier(tier: DifficultyTier) -> tuple[float, float]:
    """Return `(max_bare_pass_at_k, max_random_pass_rate)` targets for `tier`."""
    if tier == DifficultyTier.T4_FRONTIER:
        return 0.0, 0.0
    if tier == DifficultyTier.T3_HARD:
        return 0.1499, 0.02
    if tier == DifficultyTier.T2_INTERMEDIATE:
        return 0.4999, 0.05
    return 0.8499, 0.10


@dataclass(frozen=True)
class EscalationRoundRecord:
    """Audit and difficulty telemetry captured for one round of iterative escalation."""

    round_idx: int
    hardness: HardnessConfig
    audit_passed: bool
    bare_llm_pass_at_k: float | None
    random_pass_rate: float
    simple_opt_gap: float | None
    perturbation_drop_rel: float | None
    tier: DifficultyTier | None
    target_reached: bool
    action: str
    audit_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_idx": self.round_idx,
            "hardness": self.hardness.to_dict(),
            "audit_passed": self.audit_passed,
            "bare_llm_pass_at_k": self.bare_llm_pass_at_k,
            "random_pass_rate": self.random_pass_rate,
            "simple_opt_gap": self.simple_opt_gap,
            "perturbation_drop_rel": self.perturbation_drop_rel,
            "tier": self.tier.value if self.tier is not None else None,
            "target_reached": self.target_reached,
            "action": self.action,
            "audit_reasons": list(self.audit_reasons),
        }


@dataclass(frozen=True)
class SynthesisResult:
    """Outcome of `BackwardHardnessSynthesizer.synthesize(...)`."""

    task: OpenWorldTask | None
    succeeded: bool
    target_reached: bool
    rounds: tuple[EscalationRoundRecord, ...]
    failure_reason: str | None = None


class BackwardHardnessSynthesizer:
    """Witness-first metamaterial problem synthesizer with adversarial hardness escalation."""

    def __init__(
        self,
        *,
        bare_probe: BareLLMProbe | None = None,
        target_tier: DifficultyTier = DifficultyTier.T4_FRONTIER,
        target_max_bare_pass: float | None = None,
        target_max_random_pass: float | None = None,
        max_rounds: int = 3,
        bare_shots: int = 4,
        audit_random_samples: int = 64,
        local_opt_budget: int = 20,
        audit_max_random_pass_rate: float = 0.10,
        timeout_sec: float = 15.0,
    ) -> None:
        self.bare_probe: BareLLMProbe = bare_probe if bare_probe is not None else HeuristicBareProber()
        self.target_tier = target_tier
        default_bare, default_rand = _default_thresholds_for_tier(target_tier)
        self.target_max_bare_pass = (
            float(target_max_bare_pass) if target_max_bare_pass is not None else default_bare
        )
        self.target_max_random_pass = (
            float(target_max_random_pass) if target_max_random_pass is not None else default_rand
        )
        self.max_rounds = max(0, int(max_rounds))
        self.bare_shots = max(1, int(bare_shots))
        self.audit_random_samples = max(8, int(audit_random_samples))
        self.local_opt_budget = max(6, int(local_opt_budget))
        self.audit_max_random_pass_rate = float(audit_max_random_pass_rate)
        self.timeout_sec = float(timeout_sec)
        self.calibrator = PhysicsDifficultyCalibrator(
            random_samples=self.audit_random_samples,
            local_opt_budget=self.local_opt_budget,
            timeout_sec=self.timeout_sec,
        )

    def _produce_draft(
        self,
        source: str | ExternalTaskSynthesizer,
        concepts: tuple[ConceptPrimitive, ...],
        hardness: HardnessConfig,
        seed: int,
    ) -> SynthesizedDraft:
        if isinstance(source, str):
            return synthesize_physics_family(source, concepts=concepts, hardness=hardness, seed=seed)
        return source(concepts, hardness, seed)

    def _meets_target(
        self,
        tier: DifficultyTier,
        bare_pass: float,
        random_pass: float,
        simple_opt_gap: float,
    ) -> bool:
        if TIER_RANK[tier] < TIER_RANK[self.target_tier]:
            return False
        if bare_pass > self.target_max_bare_pass + 1e-12:
            return False
        if random_pass > self.target_max_random_pass + 1e-12:
            return False
        if self.target_tier == DifficultyTier.T4_FRONTIER and simple_opt_gap <= 0.0:
            return False
        return True

    def _task_rank(self, task: OpenWorldTask) -> tuple[int, float, float, float]:
        dp = task.difficulty_profile
        return (
            TIER_RANK[task.tier],
            -dp.bare_llm_pass_at_k,
            -dp.random_pass_rate,
            dp.simple_opt_gap,
        )

    def synthesize(
        self,
        source: str | ExternalTaskSynthesizer,
        *,
        task_id: str,
        concepts: tuple[ConceptPrimitive, ...] | list[ConceptPrimitive] = (),
        seed: int = 42,
        initial_hardness: HardnessConfig | None = None,
    ) -> SynthesisResult:
        """Run backward witness carving + 5-gate audit + bare-LLM escalation up to `max_rounds`."""
        concept_tuple = tuple(concepts)
        hardness = initial_hardness or HardnessConfig(
            hardness_level=1,
            target_tightness=0.72,
            perturbation_frac=0.05,
            n_coupled_objectives=3,
            de_cliche_seed=seed % 997,
        )

        history: list[EscalationRoundRecord] = []
        best_task: OpenWorldTask | None = None
        last_failure: str | None = None

        for round_idx in range(self.max_rounds + 1):
            round_seed = seed + 37 * round_idx
            try:
                draft = self._produce_draft(source, concept_tuple, hardness, round_seed)
            except Exception as exc:
                last_failure = f"Round {round_idx}: draft synthesis error: {type(exc).__name__}: {exc}"
                history.append(
                    EscalationRoundRecord(
                        round_idx=round_idx,
                        hardness=hardness,
                        audit_passed=False,
                        bare_llm_pass_at_k=None,
                        random_pass_rate=1.0,
                        simple_opt_gap=None,
                        perturbation_drop_rel=None,
                        tier=None,
                        target_reached=False,
                        action="retry_after_synth_error",
                        audit_reasons=(last_failure,),
                    )
                )
                hardness = hardness.escalate()
                continue

            audit = audit_verifier_package(
                draft.verifier_source,
                draft.candidate_schema,
                draft.witness_solution,
                random_samples=self.audit_random_samples,
                seed=round_seed,
                timeout_sec=self.timeout_sec,
                max_random_pass_rate=self.audit_max_random_pass_rate,
            )

            if not audit.passed:
                last_failure = f"Round {round_idx}: 5-gate audit failed: {'; '.join(audit.reasons)}"
                if not audit.g4_trivial_rejected:
                    action = "escalate_vacuous_verifier"
                    next_hardness = hardness.escalate()
                elif not audit.g3_witness_passed:
                    action = "relax_tightness_for_witness_margin"
                    next_hardness = HardnessConfig(
                        hardness_level=hardness.hardness_level,
                        target_tightness=max(0.35, round(hardness.target_tightness - 0.12, 4)),
                        perturbation_frac=hardness.perturbation_frac,
                        n_coupled_objectives=hardness.n_coupled_objectives,
                        de_cliche_seed=hardness.de_cliche_seed,
                    )
                else:
                    action = "escalate_after_audit_failure"
                    next_hardness = hardness.escalate()

                history.append(
                    EscalationRoundRecord(
                        round_idx=round_idx,
                        hardness=hardness,
                        audit_passed=False,
                        bare_llm_pass_at_k=None,
                        random_pass_rate=audit.random_pass_rate,
                        simple_opt_gap=None,
                        perturbation_drop_rel=None,
                        tier=None,
                        target_reached=False,
                        action=action,
                        audit_reasons=audit.reasons,
                    )
                )
                hardness = next_hardness
                continue

            # Fetch exact witness report via isolated verifier
            w_eval = run_verifier_single(
                draft.verifier_source,
                draft.witness_solution,
                timeout_sec=self.timeout_sec,
                skip_ast_check=True,
            )
            witness_report = w_eval.get("report", {})

            # Zero-LLM objective physics calibration
            cal = self.calibrator.calibrate(
                draft.verifier_source,
                draft.candidate_schema,
                draft.witness_solution,
                witness_report=witness_report,
                precomputed_random_pass_rate=audit.random_pass_rate,
                seed=round_seed,
            )

            # Bare-LLM adversarial probe (single-pass, zero-tool)
            bare_pass, bare_shots_run, probe_details = self.bare_probe.probe(
                draft.problem_statement,
                draft.candidate_schema,
                draft.verifier_source,
                shots=self.bare_shots,
                seed=round_seed,
            )

            profile = ObjectiveDifficultyProfile(
                bare_llm_pass_at_k=bare_pass,
                bare_llm_shots=bare_shots_run,
                random_pass_rate=cal.random_pass_rate,
                simple_opt_gap=cal.simple_opt_gap,
                perturbation_drop_rel=cal.perturbation_drop_rel,
                escalation_rounds=round_idx,
                probe_backend=getattr(self.bare_probe, "backend_name", type(self.bare_probe).__name__),
                probe_details={
                    "bare_probe": probe_details,
                    "physics_calibration": cal.details,
                },
            )
            tier = classify_difficulty_tier(profile)
            reached = self._meets_target(
                tier,
                bare_pass,
                cal.random_pass_rate,
                cal.simple_opt_gap,
            )

            action = "accepted_target_reached" if reached else (
                "escalate_hardness" if round_idx < self.max_rounds else "max_rounds_reached"
            )
            history.append(
                EscalationRoundRecord(
                    round_idx=round_idx,
                    hardness=hardness,
                    audit_passed=True,
                    bare_llm_pass_at_k=bare_pass,
                    random_pass_rate=cal.random_pass_rate,
                    simple_opt_gap=cal.simple_opt_gap,
                    perturbation_drop_rel=cal.perturbation_drop_rel,
                    tier=tier,
                    target_reached=reached,
                    action=action,
                )
            )

            task = OpenWorldTask(
                task_id=task_id,
                title=draft.title,
                subdomain=draft.subdomain,
                concept_tags=draft.concept_tags,
                literature_anchors=draft.literature_anchors,
                problem_statement=draft.problem_statement,
                candidate_schema=draft.candidate_schema,
                verifier_source=draft.verifier_source,
                witness_solution=draft.witness_solution,
                witness_report=witness_report,
                audit_report=audit,
                difficulty_profile=profile,
                tier=tier,
                metadata={
                    "family_id": draft.family_id,
                    "hardness": hardness.to_dict(),
                    "escalation_history": [r.to_dict() for r in history],
                },
            )

            if best_task is None or self._task_rank(task) > self._task_rank(best_task):
                best_task = task

            if reached:
                return SynthesisResult(
                    task=task,
                    succeeded=True,
                    target_reached=True,
                    rounds=tuple(history),
                    failure_reason=None,
                )

            # Escalate hardness for the next round
            hardness = hardness.escalate()

        return SynthesisResult(
            task=best_task,
            succeeded=best_task is not None,
            target_reached=False,
            rounds=tuple(history),
            failure_reason=None if best_task is not None else last_failure,
        )
