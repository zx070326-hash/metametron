"""Backward Witness-First Carving (`y* -> x`) & Adversarial Witness-Updating Hardness Synthesizer.

Implements:
  - `classify_difficulty_tier(profile)`: deterministic T1_FOUNDATION -> T4_FRONTIER classifier
    supporting BOTH fast offline physics/bare-LLM calibration AND real 10-call `gpt-6.2-sol (high)`
    Coding-Agent ruler calibration (preventing fake T4 inflation on tasks solved early by Coding Agents).
  - `BackwardHardnessSynthesizer`: discovers strong witness `y*` first, carves Pareto targets
    `J* - delta`, runs 5-gate physical audit (G1-G5), runs zero-LLM 10/60-call black-box &
    T1 surrogate-mirage calibration (`BudgetedBlackBoxProbe`), runs optional `CodexTaskAuditor`
    self-audit and `CodingAgentProbe` 10-call ruler, and escalates hardness monotonically —
    harvesting any superior agent/probe candidate as `incumbent_witness` for the next round!
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
from typing import TYPE_CHECKING, Any

from metron.generator.bare_llm_probe import (
    BareLLMProbe,
    HeuristicBareProber,
    PhysicsDifficultyCalibrator,
)
from metron.generator.codex_auditor import TaskAuditor
from metron.generator.coding_agent_probe import (
    BudgetedBlackBoxProbe,
    CodingAgentProbe,
    CodingAgentProbeResult,
)
from metron.generator.engines import (
    ALL_BUILTIN_FAMILIES,
    FRONTIER_FAMILY_SYNTHESIZERS,
    PDE_SKFEM_FAMILY_SYNTHESIZERS,
    WHITEBOX_2D_FAMILY_SYNTHESIZERS,
    ExternalTaskSynthesizer,
    HardnessConfig,
    SynthesizedDraft,
    synthesize_frontier_family,
    synthesize_pde_skfem_family,
    synthesize_whitebox_2d_family,
    upgrade_multiband_emc_to_track_a,
)

if TYPE_CHECKING:
    from metron.packs.loader import GeneratorDomainPack as DomainContext
from metron.generator.external_solvers import cross_validate_task_physics
from metron.packs import load_pack_script

export_public_materials_json = load_pack_script("metamaterials", "materials_lib.py").export_public_materials_json
from metron.generator.schema import (
    TIER_RANK,
    TRACK_BLACKBOX_DISCOVERY,
    TRACK_WHITEBOX_MULTIFIDELITY,
    VALID_TRACKS,
    CodexAuditReport,
    ConceptPrimitive,
    DifficultyTier,
    ObjectiveDifficultyProfile,
    OpenWorldTask,
)
from metron.generator.verifier_audit import (
    audit_verifier_package,
    run_verifier_single,
)


def classify_difficulty_tier(profile: ObjectiveDifficultyProfile) -> DifficultyTier:
    """Deterministically assign T1-T4 strictly from `ObjectiveDifficultyProfile`.

    When `profile.coding_agent_passed is not None`, applies the strict Coding-Agent 10-call
    ruler so tasks solved trivially (calls 1-5) can NEVER be inflated to T3_HARD or T4_FRONTIER:
      - T4_FRONTIER: genuinely stumps multi-turn Coding Agent (`passed == False`), stumps bare LLM,
        zero random pass rate, and stumps 10-call blind black-box optimizer.
      - T3_HARD (Advanced): either stumps Coding Agent with marginal edge, OR stumps bare LLM
        and requires late Coding-Agent convergence (`first_pass_call >= 6` of 10).
      - T2_INTERMEDIATE: solved by Coding Agent in <= 5 calls (or moderate bare-LLM pass rate).
      - T1_FOUNDATION: solved easily by bare LLM or high random feasibility (>= 5%).
    """
    bare = float(profile.bare_llm_pass_at_k)
    rand = float(profile.random_pass_rate)
    gap = float(profile.simple_opt_gap)

    if profile.coding_agent_passed is not None:
        ca_calls = profile.coding_agent_calls_used
        # Never classify an infrastructure/0-call failure as a valid Coding-Agent stump!
        if ca_calls is not None and ca_calls <= 0 and not profile.coding_agent_passed:
            # Fall back to offline calibration when ruler made 0 oracle calls
            pass
        else:
            ca_passed = bool(profile.coding_agent_passed)
            ca_first = profile.coding_agent_first_pass
            bare10_passed = profile.bare_10call_passed
            bare10_first = profile.bare_10call_first_pass
            blind10_passed = profile.blind_opt_10call_passed

            if (
                rand >= 0.05
                or bare >= 0.50
                or (bare10_passed is True and (bare10_first is None or bare10_first <= 4))
            ):
                return DifficultyTier.T1_FOUNDATION

            if (
                not ca_passed
                and bare10_passed is not True
                and bare <= 0.0
                and rand <= 0.0
                and blind10_passed is not True
            ):
                return DifficultyTier.T4_FRONTIER

            if not ca_passed and rand <= 0.02 and blind10_passed is not True:
                return DifficultyTier.T3_HARD

            if (
                ca_passed
                and ca_first is not None
                and ca_first >= 6
                and bare10_passed is not True
                and bare < 0.15
                and rand <= 0.01
                and blind10_passed is not True
            ):
                return DifficultyTier.T3_HARD

            return DifficultyTier.T2_INTERMEDIATE

    # Offline / bare-only fallback (preserves strict backward compatibility with v1 tests)
    if profile.blind_opt_10call_passed is True:
        if bare < 0.50 and rand < 0.05:
            return DifficultyTier.T2_INTERMEDIATE
        return DifficultyTier.T1_FOUNDATION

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


def _escalate_hardness_v2(
    hardness: HardnessConfig,
    *,
    aggressive: bool = False,
    preserve_physics_instance: bool = False,
) -> HardnessConfig:
    """Monotonically tighten hardness; allows pushing tightness up to 0.985 on agent breakthroughs."""
    if not aggressive:
        return hardness.escalate()
    next_tight = min(
        0.985,
        max(hardness.target_tightness + 0.025, 1.0 - 0.45 * (1.0 - hardness.target_tightness)),
    )
    next_pert = (
        hardness.perturbation_frac
        if preserve_physics_instance
        else min(0.085, round(hardness.perturbation_frac + 0.010, 4))
    )
    next_obj = min(5, hardness.n_coupled_objectives + 1)
    return HardnessConfig(
        hardness_level=hardness.hardness_level if preserve_physics_instance else (hardness.hardness_level + 1),
        target_tightness=round(next_tight, 4),
        perturbation_frac=next_pert,
        n_coupled_objectives=next_obj,
        de_cliche_seed=hardness.de_cliche_seed,
    )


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
    coding_agent_passed: bool | None = None
    coding_agent_first_pass: int | None = None
    witness_upgraded_from_probe: bool = False
    codex_audit_approved: bool | None = None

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
            "coding_agent_passed": self.coding_agent_passed,
            "coding_agent_first_pass": self.coding_agent_first_pass,
            "witness_upgraded_from_probe": self.witness_upgraded_from_probe,
            "codex_audit_approved": self.codex_audit_approved,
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
    """Witness-first metamaterial synthesizer with adversarial witness-updating escalation."""

    def __init__(
        self,
        *,
        bare_probe: BareLLMProbe | None = None,
        coding_agent_probe: CodingAgentProbe | None = None,
        run_bare_10call: bool = False,
        coding_agent_max_calls: int = 10,
        secondary_budget_calls: int | None = None,
        track: str | None = None,
        run_external_solver_validation: bool = False,
        codex_auditor: TaskAuditor | None = None,
        require_codex_audit: bool = False,
        target_tier: DifficultyTier = DifficultyTier.T4_FRONTIER,
        target_max_bare_pass: float | None = None,
        target_max_random_pass: float | None = None,
        max_rounds: int = 3,
        bare_shots: int = 4,
        audit_random_samples: int = 64,
        local_opt_budget: int = 20,
        run_blackbox_baseline: bool = True,
        blackbox_budget_full: int = 40,
        audit_max_random_pass_rate: float = 0.10,
        timeout_sec: float = 20.0,
        domain_context: DomainContext | None = None,
    ) -> None:
        if track is not None and track not in VALID_TRACKS:
            raise ValueError(f"Unsupported track {track!r}; expected one of {VALID_TRACKS}")
        self.domain_context = domain_context
        self.bare_probe: BareLLMProbe = bare_probe if bare_probe is not None else HeuristicBareProber()
        self.coding_agent_probe: CodingAgentProbe | None = coding_agent_probe
        self.run_bare_10call = bool(run_bare_10call)
        self.coding_agent_max_calls = max(1, int(coding_agent_max_calls))
        self.secondary_budget_calls = (
            int(secondary_budget_calls) if secondary_budget_calls is not None else None
        )
        self.track = track
        self.run_external_solver_validation = bool(run_external_solver_validation)
        self.codex_auditor: TaskAuditor | None = codex_auditor
        self.require_codex_audit = bool(require_codex_audit)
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
        self.run_blackbox_baseline = bool(run_blackbox_baseline)
        self.blackbox_budget_full = max(10, int(blackbox_budget_full))
        self.audit_max_random_pass_rate = float(audit_max_random_pass_rate)
        self.timeout_sec = float(timeout_sec)
        self.calibrator = PhysicsDifficultyCalibrator(
            random_samples=self.audit_random_samples,
            local_opt_budget=self.local_opt_budget,
            timeout_sec=self.timeout_sec,
        )
        self.blackbox_probe = BudgetedBlackBoxProbe(timeout_sec=max(self.timeout_sec, 25.0))

    def _produce_draft(
        self,
        source: str | ExternalTaskSynthesizer,
        concepts: tuple[ConceptPrimitive, ...],
        hardness: HardnessConfig,
        seed: int,
        incumbent_witness: dict[str, Any] | None = None,
    ) -> SynthesizedDraft:
        if isinstance(source, str):
            if source in FRONTIER_FAMILY_SYNTHESIZERS:
                draft = synthesize_frontier_family(
                    source,
                    concepts=concepts,
                    hardness=hardness,
                    seed=seed,
                    incumbent_witness=incumbent_witness,
                )
                if (
                    source == "multiband_photonic_thermal_rf_metasurface"
                    and self.track == TRACK_WHITEBOX_MULTIFIDELITY
                ):
                    return upgrade_multiband_emc_to_track_a(draft)
                return draft
            if source in WHITEBOX_2D_FAMILY_SYNTHESIZERS:
                return synthesize_whitebox_2d_family(
                    source,
                    concepts=concepts,
                    hardness=hardness,
                    seed=seed,
                    incumbent_witness=incumbent_witness,
                )
            if source in PDE_SKFEM_FAMILY_SYNTHESIZERS:
                return synthesize_pde_skfem_family(
                    source,
                    concepts=concepts,
                    hardness=hardness,
                    seed=seed,
                    incumbent_witness=incumbent_witness,
                )
            raise KeyError(
                f"Unknown built-in family {source!r}. Available: {list(ALL_BUILTIN_FAMILIES)}"
            )

        # Custom ExternalTaskSynthesizer: pass incumbent_witness if accepted by signature
        try:
            sig = inspect.signature(source)
            if "incumbent_witness" in sig.parameters:
                return source(concepts, hardness, seed, incumbent_witness=incumbent_witness)  # type: ignore[call-arg]
        except Exception:
            pass
        return source(concepts, hardness, seed)

    def _meets_target(
        self,
        tier: DifficultyTier,
        bare_pass: float,
        random_pass: float,
        simple_opt_gap: float,
        codex_audit: CodexAuditReport | None,
    ) -> bool:
        if self.require_codex_audit and (codex_audit is None or not codex_audit.approved):
            return False
        if TIER_RANK[tier] < TIER_RANK[self.target_tier]:
            return False
        if bare_pass > self.target_max_bare_pass + 1e-12:
            return False
        if random_pass > self.target_max_random_pass + 1e-12:
            return False
        if self.target_tier == DifficultyTier.T4_FRONTIER and simple_opt_gap <= 0.0:
            return False
        return True

    def _task_rank(self, task: OpenWorldTask) -> tuple[int, int, int, float, float, float]:
        dp = task.difficulty_profile
        codex_ok = (
            1
            if (not self.require_codex_audit or (task.codex_audit is not None and task.codex_audit.approved))
            else 0
        )
        stumped_ca = (
            1
            if (dp.coding_agent_passed is False and (dp.coding_agent_calls_used or 0) > 0)
            else 0
        )
        return (
            codex_ok,
            TIER_RANK[task.tier],
            stumped_ca,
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
        initial_incumbent_witness: dict[str, Any] | None = None,
    ) -> SynthesisResult:
        """Run backward witness carving + 5-gate audit + black-box/coding-agent escalation."""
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
        incumbent_witness: dict[str, Any] | None = initial_incumbent_witness
        instance_seed = int(seed)

        for round_idx in range(self.max_rounds + 1):
            round_seed = instance_seed
            try:
                draft = self._produce_draft(
                    source,
                    concept_tuple,
                    hardness,
                    round_seed,
                    incumbent_witness=incumbent_witness,
                )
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
                instance_seed = int(seed) + 37 * (round_idx + 1)
                incumbent_witness = None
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
                    instance_seed = int(seed) + 37 * (round_idx + 1)
                    incumbent_witness = None
                elif not audit.g3_witness_passed:
                    action = "relax_tightness_for_witness_margin"
                    next_hardness = HardnessConfig(
                        hardness_level=hardness.hardness_level,
                        target_tightness=max(0.35, round(hardness.target_tightness - 0.08, 4)),
                        perturbation_frac=hardness.perturbation_frac,
                        n_coupled_objectives=hardness.n_coupled_objectives,
                        de_cliche_seed=hardness.de_cliche_seed,
                    )
                else:
                    action = "escalate_after_audit_failure"
                    next_hardness = hardness.escalate()
                    instance_seed = int(seed) + 37 * (round_idx + 1)
                    incumbent_witness = None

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

            w_eval = run_verifier_single(
                draft.verifier_source,
                draft.witness_solution,
                timeout_sec=self.timeout_sec,
                skip_ast_check=True,
            )
            witness_report = w_eval.get("report", {})
            witness_score = float(witness_report.get("primary_score", 0.0) or 0.0)

            # Zero-LLM objective physics calibration
            cal = self.calibrator.calibrate(
                draft.verifier_source,
                draft.candidate_schema,
                draft.witness_solution,
                witness_report=witness_report,
                precomputed_random_pass_rate=audit.random_pass_rate,
                seed=round_seed,
            )

            # Stage A: 10-call / 60-call blind black-box baseline + T1 surrogate-mirage check
            bb_res = (
                self.blackbox_probe.run(
                    draft.verifier_source,
                    draft.candidate_schema,
                    witness_report=witness_report,
                    budget_fast=10,
                    budget_full=self.blackbox_budget_full,
                    seed=round_seed,
                )
                if self.run_blackbox_baseline
                else None
            )

            # Resolve Track A / Track B assets & problem statement cleanly for this draft
            eff_track = self.track or draft.track or TRACK_BLACKBOX_DISCOVERY
            eff_statement = (
                str(draft.metadata["track_b_problem_statement"])
                if (
                    eff_track == TRACK_BLACKBOX_DISCOVERY
                    and isinstance(draft.metadata, dict)
                    and draft.metadata.get("track_b_problem_statement")
                )
                else draft.problem_statement
            )
            eff_pub_mats = draft.public_materials
            draft_domain_id = (draft.metadata or {}).get("domain_id") or (
                self.domain_context.domain_id if self.domain_context is not None else None
            )
            if eff_pub_mats is None and draft.public_material_ids and draft_domain_id in (None, "", "metamaterials"):
                eff_pub_mats = export_public_materials_json(draft.public_material_ids)
            eff_low_fid = (
                draft.low_fidelity_baseline_source
                if eff_track == TRACK_WHITEBOX_MULTIFIDELITY
                else None
            )

            # Bare-LLM single-pass zero-tool probe
            bare_pass, bare_shots_run, probe_details = self.bare_probe.probe(
                eff_statement,
                draft.candidate_schema,
                draft.verifier_source,
                shots=self.bare_shots,
                seed=round_seed,
            )

            # Optional Stage B: Real 10-call Coding-Agent ruler (`gpt-6.2-sol high`)
            ca_res: CodingAgentProbeResult | None = None
            bare10_res: CodingAgentProbeResult | None = None
            if self.coding_agent_probe is not None:
                eval_fn = self.coding_agent_probe.evaluate_task
                extra_eval_kwargs: dict[str, Any] = {}
                try:
                    sig = inspect.signature(eval_fn)
                    has_var_kw = any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                    )
                    if has_var_kw or "track" in sig.parameters:
                        extra_eval_kwargs["track"] = eff_track
                    if has_var_kw or "public_materials" in sig.parameters:
                        extra_eval_kwargs["public_materials"] = (
                            eff_pub_mats if eff_track == TRACK_WHITEBOX_MULTIFIDELITY else None
                        )
                    if has_var_kw or "low_fidelity_baseline_source" in sig.parameters:
                        extra_eval_kwargs["low_fidelity_baseline_source"] = eff_low_fid
                    if has_var_kw or "secondary_max_calls" in sig.parameters:
                        extra_eval_kwargs["secondary_max_calls"] = self.secondary_budget_calls
                except Exception:
                    pass

                if self.run_bare_10call:
                    bare10_res = eval_fn(
                        task_id=task_id,
                        title=draft.title,
                        subdomain=draft.subdomain,
                        problem_statement=eff_statement,
                        candidate_schema=draft.candidate_schema,
                        verifier_source=draft.verifier_source,
                        mode="tier1_bare_llm",
                        max_calls=self.coding_agent_max_calls,
                        **extra_eval_kwargs,
                    )
                ca_res = eval_fn(
                    task_id=task_id,
                    title=draft.title,
                    subdomain=draft.subdomain,
                    problem_statement=eff_statement,
                    candidate_schema=draft.candidate_schema,
                    verifier_source=draft.verifier_source,
                    mode="tier2_coding_agent",
                    max_calls=self.coding_agent_max_calls,
                    **extra_eval_kwargs,
                )

            # Optional Codex Self-Audit (`gpt-6.2-sol`, single-family, Track A & Track B aware)
            codex_audit_rep: CodexAuditReport | None = None
            if self.codex_auditor is not None:
                audit_fn = self.codex_auditor.audit
                extra_audit_kwargs: dict[str, Any] = {}
                try:
                    asig = inspect.signature(audit_fn)
                    a_var_kw = any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in asig.parameters.values()
                    )
                    if a_var_kw or "track" in asig.parameters:
                        extra_audit_kwargs["track"] = eff_track
                    if a_var_kw or "public_materials" in asig.parameters:
                        extra_audit_kwargs["public_materials"] = (
                            eff_pub_mats if eff_track == TRACK_WHITEBOX_MULTIFIDELITY else None
                        )
                    if a_var_kw or "low_fidelity_baseline_source" in asig.parameters:
                        extra_audit_kwargs["low_fidelity_baseline_source"] = eff_low_fid
                    if (a_var_kw or "domain_context" in asig.parameters) and self.domain_context is not None:
                        extra_audit_kwargs["domain_context"] = self.domain_context
                except Exception:
                    pass
                codex_audit_rep = audit_fn(
                    title=draft.title,
                    subdomain=draft.subdomain,
                    problem_statement=eff_statement,
                    candidate_schema=draft.candidate_schema,
                    verifier_source=draft.verifier_source,
                    witness_report=witness_report,
                    **extra_audit_kwargs,
                )

            ca_witness_ratio: float | None = None
            if ca_res is not None and ca_res.best_primary_score is not None and abs(witness_score) > 1e-6:
                ca_witness_ratio = float(ca_res.best_primary_score) / abs(witness_score)

            cal_mode = "coding_agent_10call" if ca_res is not None else (
                "bare_llm" if getattr(self.bare_probe, "backend_name", "").startswith("bare_") else "offline"
            )
            probe_payload: dict[str, Any] = {
                "bare_probe": probe_details,
                "physics_calibration": cal.details,
            }
            if bb_res is not None:
                probe_payload["blackbox_baseline"] = {
                    "passed_10call": bb_res.passed_10call,
                    "passed_60call": bb_res.passed_60call,
                    "best_margin_10call": bb_res.best_margin_10call,
                    "best_margin_60call": bb_res.best_margin_60call,
                    "surrogate_mirage_gap": bb_res.surrogate_mirage_gap,
                }
            if bare10_res is not None:
                probe_payload["bare_10call"] = bare10_res.to_dict(include_candidate=False)
            if ca_res is not None:
                probe_payload["coding_agent_10call"] = ca_res.to_dict(include_candidate=False)

            profile = ObjectiveDifficultyProfile(
                bare_llm_pass_at_k=bare_pass,
                bare_llm_shots=bare_shots_run,
                random_pass_rate=cal.random_pass_rate,
                simple_opt_gap=cal.simple_opt_gap,
                perturbation_drop_rel=cal.perturbation_drop_rel,
                escalation_rounds=round_idx,
                probe_backend=(
                    getattr(self.coding_agent_probe, "backend_name", "coding_agent_probe")
                    if ca_res is not None
                    else getattr(self.bare_probe, "backend_name", type(self.bare_probe).__name__)
                ),
                probe_details=probe_payload,
                blind_opt_10call_passed=bb_res.passed_10call if bb_res is not None else None,
                blind_opt_60call_passed=bb_res.passed_60call if bb_res is not None else None,
                surrogate_mirage_gap=bb_res.surrogate_mirage_gap if bb_res is not None else None,
                bare_10call_passed=bare10_res.passed if bare10_res is not None else None,
                bare_10call_first_pass=bare10_res.first_pass_call if bare10_res is not None else None,
                coding_agent_passed=ca_res.passed if ca_res is not None else None,
                coding_agent_first_pass=ca_res.first_pass_call if ca_res is not None else None,
                coding_agent_calls_used=ca_res.calls_used if ca_res is not None else None,
                coding_agent_best_margin=ca_res.best_min_margin if ca_res is not None else None,
                coding_agent_best_score=ca_res.best_primary_score if ca_res is not None else None,
                coding_agent_witness_ratio=ca_witness_ratio,
                coding_agent_timed_out=ca_res.timed_out if ca_res is not None else None,
                coding_agent_wall_sec=ca_res.wall_sec if ca_res is not None else None,
                coding_agent_model=ca_res.model if ca_res is not None else "",
                calibration_mode=cal_mode,
                coding_agent_track=eff_track if ca_res is not None else "",
                coding_agent_max_calls=ca_res.max_calls if ca_res is not None else None,
                secondary_budget_calls=self.secondary_budget_calls,
                secondary_budget_metadata=(
                    dict(ca_res.secondary_budget_metadata)
                    if (ca_res is not None and getattr(ca_res, "secondary_budget_metadata", None))
                    else (
                        {"secondary_max_calls": self.secondary_budget_calls}
                        if self.secondary_budget_calls is not None
                        else {}
                    )
                ),
            )
            tier = classify_difficulty_tier(profile)
            reached = self._meets_target(
                tier,
                bare_pass,
                cal.random_pass_rate,
                cal.simple_opt_gap,
                codex_audit_rep,
            )

            # Adversarial Witness-Updating Harvest: if Coding Agent or Black-Box probe passed with a
            # strong candidate, adopt it as the upgraded incumbent_witness for next round!
            witness_upgraded = False
            preserve_instance = False
            if not reached and round_idx < self.max_rounds:
                if (
                    ca_res is not None
                    and ca_res.passed
                    and isinstance(ca_res.best_candidate, dict)
                    and (ca_res.best_primary_score is None or ca_res.best_primary_score >= witness_score * 0.99)
                ):
                    incumbent_witness = dict(ca_res.best_candidate)
                    witness_upgraded = True
                    preserve_instance = True
                elif (
                    ca_res is not None
                    and ca_res.passed
                    and isinstance(draft.witness_solution, dict)
                ):
                    # Agent cracked loose thresholds with a weaker design: keep our existing stronger witness
                    # on the same physics instance and carve strictly tighter!
                    incumbent_witness = dict(draft.witness_solution)
                    preserve_instance = True
                elif (
                    bb_res is not None
                    and bb_res.passed_60call
                    and isinstance(bb_res.best_candidate_60call, dict)
                    and (bb_res.best_score_60call is None or bb_res.best_score_60call >= witness_score * 0.99)
                ):
                    incumbent_witness = dict(bb_res.best_candidate_60call)
                    witness_upgraded = True
                    preserve_instance = True
                else:
                    incumbent_witness = None
                    instance_seed = int(seed) + 37 * (round_idx + 1)

            action = (
                "accepted_target_reached"
                if reached
                else (
                    "escalate_with_adopted_witness"
                    if witness_upgraded
                    else ("escalate_hardness" if round_idx < self.max_rounds else "max_rounds_reached")
                )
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
                    coding_agent_passed=ca_res.passed if ca_res is not None else None,
                    coding_agent_first_pass=ca_res.first_pass_call if ca_res is not None else None,
                    witness_upgraded_from_probe=witness_upgraded,
                    codex_audit_approved=codex_audit_rep.approved if codex_audit_rep is not None else None,
                )
            )

            # Preserve non-witness draft metadata (e.g., track_b_problem_statement, ast_dedup, synthesis_mode)
            task_meta: dict[str, Any] = {
                str(k): v
                for k, v in (draft.metadata or {}).items()
                if "witness" not in str(k).lower() and str(k) != "config"
            }
            task_meta.update(
                {
                    "family_id": draft.family_id,
                    "hardness": hardness.to_dict(),
                    "golden_seed_id": draft.metadata.get("golden_seed_id"),
                    "escalation_history": [r.to_dict() for r in history],
                }
            )
            if draft.public_material_ids:
                task_meta["public_material_ids"] = list(draft.public_material_ids)
            if self.domain_context is not None and "domain_id" not in task_meta:
                task_meta["domain_id"] = self.domain_context.domain_id
            if self.run_external_solver_validation:
                task_meta["external_solver_validation"] = cross_validate_task_physics(
                    draft, draft.witness_solution, timeout_sec=self.timeout_sec
                )

            task = OpenWorldTask(
                task_id=task_id,
                title=draft.title,
                subdomain=draft.subdomain,
                concept_tags=draft.concept_tags,
                literature_anchors=draft.literature_anchors,
                problem_statement=eff_statement,
                candidate_schema=draft.candidate_schema,
                verifier_source=draft.verifier_source,
                witness_solution=draft.witness_solution,
                witness_report=witness_report,
                audit_report=audit,
                difficulty_profile=profile,
                tier=tier,
                metadata=task_meta,
                codex_audit=codex_audit_rep,
                track=eff_track,
                public_materials=eff_pub_mats if eff_track == TRACK_WHITEBOX_MULTIFIDELITY else None,
                low_fidelity_baseline_source=eff_low_fid,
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

            hardness = _escalate_hardness_v2(
                hardness,
                aggressive=(ca_res is not None and ca_res.passed),
                preserve_physics_instance=preserve_instance,
            )

        return SynthesisResult(
            task=best_task,
            succeeded=best_task is not None,
            target_reached=False,
            rounds=tuple(history),
            failure_reason=None if best_task is not None else last_failure,
        )
