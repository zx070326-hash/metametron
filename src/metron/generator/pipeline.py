"""FrontierGeneratorPipeline: Standalone Benchmark Synthesis & Closed-Loop RSI Escalation.

Orchestrates multi-domain `SpecMutator`s, optional LLM-assisted `ProposerHook`s, and
`TaskQualityGate` to produce verified `FrontierBenchmark` collections:
  - `generate_from_seeds(...)`: standalone frontier benchmark creation (Benchmark #1)
  - `escalate_from_feedback(...)`: closed-loop RSI escalation driven by Actor outcomes
    (shortcut successes) and `VerifierCertificate` blind spots.

Zero dependency on external LLM APIs for deterministic/unit execution.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import is_dataclass
from typing import Any, Callable, Mapping, Sequence

from metron.core.spi import DomainPack, DomainRegistry
from metron.core.types import Spec
from metron.generator.mutators import (
    MutationContext,
    SpecMutator,
    build_default_baseline_for_domain,
    build_default_mutators,
)
from metron.generator.quality_gate import TaskQualityGate
from metron.generator.schema import (
    ALL_CHALLENGE_AXES,
    ChallengeAxis,
    FrontierBenchmark,
    GeneratedTask,
    QualityGateReport,
    SeedTask,
    TaskProposal,
    seal_spec,
)

ProposerHook = Callable[
    [MutationContext, tuple[ChallengeAxis, ...]],
    Sequence[TaskProposal],
]


def _normalize_axes(
    axes: Sequence[ChallengeAxis | str] | None,
) -> tuple[ChallengeAxis, ...]:
    if axes is None:
        return ALL_CHALLENGE_AXES
    out: list[ChallengeAxis] = []
    seen: set[ChallengeAxis] = set()
    for a in axes:
        ax = a if isinstance(a, ChallengeAxis) else ChallengeAxis(str(a))
        if ax not in seen:
            seen.add(ax)
            out.append(ax)
    return tuple(out)


def _normalize_seed(item: Spec | SeedTask) -> SeedTask:
    if isinstance(item, SeedTask):
        return item
    if isinstance(item, Spec):
        return SeedTask(spec=seal_spec(item))
    raise TypeError(f"Expected Spec or SeedTask, got {type(item).__name__}.")


def _resolve_domain_pack(
    domain_id: str,
    domain_packs: Mapping[str, DomainPack] | DomainRegistry | None,
) -> DomainPack:
    if isinstance(domain_packs, DomainRegistry):
        return domain_packs.get(domain_id)
    if isinstance(domain_packs, Mapping):
        if domain_id not in domain_packs:
            raise KeyError(
                f"DomainPack '{domain_id}' not found in domain_packs "
                f"(available: {sorted(domain_packs.keys())})."
            )
        return domain_packs[domain_id]
    if domain_packs is None:
        from metron.domains import get_default_registry

        return get_default_registry().get(domain_id)
    raise TypeError(f"Unsupported domain_packs container: {type(domain_packs).__name__}.")


def _obj_get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _parse_actor_outcome(raw: Any) -> dict[str, Any]:
    """Normalize dict / EpisodeOutcome / CandidateRecord actor outcomes."""
    domain_id = str(_obj_get(raw, "domain_id") or _obj_get(raw, "domain_pack_id") or "")
    task_id = str(_obj_get(raw, "task_id") or "")
    spec_digest = str(_obj_get(raw, "spec_digest") or "")
    candidate_id = str(_obj_get(raw, "candidate_id") or _obj_get(raw, "candidate_digest") or "")

    passed = _obj_get(raw, "passed")
    admitted = _obj_get(raw, "admitted")
    if admitted is None:
        status = str(_obj_get(raw, "admission_status") or _obj_get(raw, "verdict") or "")
        if status:
            admitted = status.upper() == "ADMITTED"
        elif passed is not None:
            admitted = bool(passed)
        else:
            admitted = False

    raw_cand = _obj_get(raw, "raw_candidate")
    if raw_cand is None:
        raw_cand = _obj_get(raw, "candidate")
    descriptors = dict(_obj_get(raw, "descriptors") or {})
    metrics = dict(_obj_get(raw, "metrics") or {})
    primary_score = _obj_get(raw, "primary_score")
    if primary_score is None:
        primary_score = _obj_get(raw, "best_primary")
    faults = tuple(str(f) for f in (_obj_get(raw, "faults") or ()))

    return {
        "domain_id": domain_id,
        "task_id": task_id,
        "spec_digest": spec_digest,
        "candidate_id": candidate_id,
        "admitted": bool(admitted),
        "primary_score": float(primary_score) if isinstance(primary_score, (int, float)) else None,
        "raw_candidate": raw_cand if isinstance(raw_cand, dict) else None,
        "descriptors": descriptors,
        "metrics": metrics,
        "faults": faults,
    }


def _parse_verifier_certificate(raw: Any) -> dict[str, Any]:
    """Normalize `metron.verifier.schema.VerifierCertificate` instances or dicts."""
    verdict = str(_obj_get(raw, "verdict") or "")
    t1_oracle_replaced = bool(_obj_get(raw, "t1_oracle_replaced", False))
    t1_faults = tuple(_obj_get(raw, "t1_physics_faults") or ())
    t1_disc = float(_obj_get(raw, "t1_predicted_discrepancy_rel", 0.0) or 0.0)
    t2_failed = tuple(_obj_get(raw, "t2_failed_predicates") or ())
    t3_pref = float(_obj_get(raw, "t3_preference_score", 0.0) or 0.0)
    rec_target = str(_obj_get(raw, "recommended_actor_target") or "none")
    return {
        "verifier_version": str(_obj_get(raw, "verifier_version") or ""),
        "verifier_digest": str(_obj_get(raw, "verifier_digest") or ""),
        "task_id": str(_obj_get(raw, "task_id") or ""),
        "candidate_id": str(_obj_get(raw, "candidate_id") or ""),
        "domain_id": str(_obj_get(raw, "domain_id") or ""),
        "verdict": verdict,
        "t1_oracle_replaced": t1_oracle_replaced,
        "t1_physics_faults": t1_faults,
        "t1_predicted_discrepancy_rel": t1_disc,
        "t2_failed_predicates": t2_failed,
        "t3_preference_score": t3_pref,
        "recommended_actor_target": rec_target,
        "is_dataclass_cert": is_dataclass(raw),
    }


def _classify_rejection(report: QualityGateReport) -> str:
    if not report.spec_valid:
        return "invalid_spec"
    if report.duplicate:
        return "duplicate"
    if not report.nontrivial:
        return "trivial"
    if not report.solvable:
        return "unsolvable"
    return "other"


class FrontierGeneratorPipeline:
    """Automated Frontier Task Generator pipeline (Artifact 1 / `AI-G`)."""

    def __init__(
        self,
        *,
        mutators: Sequence[SpecMutator] | None = None,
        quality_gate: TaskQualityGate | None = None,
        proposer_hook: ProposerHook | None = None,
        seed: int = 20261129,
    ) -> None:
        self.mutators: tuple[SpecMutator, ...] = (
            tuple(mutators) if mutators is not None else build_default_mutators()
        )
        self.quality_gate: TaskQualityGate = (
            quality_gate if quality_gate is not None else TaskQualityGate()
        )
        self.proposer_hook: ProposerHook | None = proposer_hook
        self.seed = int(seed)
        self.last_rejected_reports: list[tuple[TaskProposal, QualityGateReport]] = []

    def _inspect_seed_baseline(
        self, seed_task: SeedTask, domain_pack: DomainPack
    ) -> tuple[dict[str, Any] | None, dict[str, Any], dict[str, float]]:
        base_cand = seed_task.baseline_candidate or build_default_baseline_for_domain(
            domain_pack.pack_id, seed_task.spec
        )
        descriptors: dict[str, Any] = dict(seed_task.metadata.get("baseline_descriptors") or {})
        metrics: dict[str, float] = dict(seed_task.metadata.get("baseline_metrics") or {})

        if base_cand is not None:
            try:
                canon = domain_pack.canonicalize(base_cand, seed_task.spec)
                if not descriptors:
                    descriptors = dict(canon.descriptors)
                if not metrics and not canon.feasibility_faults:
                    ev = domain_pack.evaluate_reference(
                        canon, seed_task.spec, fidelity_tier="reference"
                    )
                    metrics = {
                        k: float(v)
                        for k, v in ev.metrics.items()
                        if isinstance(v, (int, float)) and not isinstance(v, bool)
                    }
            except Exception:
                pass
        return base_cand, descriptors, metrics

    def _collect_proposals_round_robin(
        self,
        ctx: MutationContext,
        selected_axes: tuple[ChallengeAxis, ...],
    ) -> list[TaskProposal]:
        buckets: dict[ChallengeAxis, list[TaskProposal]] = {ax: [] for ax in selected_axes}

        for mut in self.mutators:
            if mut.axis not in buckets:
                continue
            if not mut.applies_to(ctx.domain_id):
                continue
            for prop in mut.mutate(ctx):
                if prop.axis in buckets:
                    buckets[prop.axis].append(prop)

        if self.proposer_hook is not None:
            hook_props = self.proposer_hook(ctx, selected_axes) or ()
            for prop in hook_props:
                if prop.axis in buckets:
                    buckets[prop.axis].append(prop)

        ordered: list[TaskProposal] = []
        max_len = max((len(v) for v in buckets.values()), default=0)
        for i in range(max_len):
            for ax in selected_axes:
                if i < len(buckets[ax]):
                    ordered.append(buckets[ax][i])
        return ordered

    def generate_from_seeds(
        self,
        seeds: Sequence[Spec | SeedTask],
        *,
        domain_packs: Mapping[str, DomainPack] | DomainRegistry | None = None,
        max_per_seed: int = 4,
        axes: Sequence[ChallengeAxis | str] | None = None,
        benchmark_id: str = "metron-frontier-bench-v1",
        benchmark_name: str = "Metron-Frontier Bench",
        version: str = "1.0.0",
        reset_gate_dedup: bool = True,
    ) -> FrontierBenchmark:
        """Generate a curated, quality-gated `FrontierBenchmark` from seed specifications."""
        if max_per_seed < 1:
            raise ValueError("max_per_seed must be >= 1.")
        selected_axes = _normalize_axes(axes)
        norm_seeds = [_normalize_seed(s) for s in seeds]

        if reset_gate_dedup:
            self.quality_gate.reset_dedup()
        for st in norm_seeds:
            self.quality_gate.register_seen(st.spec)

        accepted: list[GeneratedTask] = []
        rejected_log: list[tuple[TaskProposal, QualityGateReport]] = []
        rejection_counts: Counter[str] = Counter()

        for seed_idx, seed_task in enumerate(norm_seeds):
            pack = _resolve_domain_pack(seed_task.domain_id, domain_packs)
            base_cand, base_desc, base_metrics = self._inspect_seed_baseline(seed_task, pack)
            ctx = MutationContext(
                seed_spec=seed_task.spec,
                domain_pack=pack,
                baseline_candidate=base_cand,
                baseline_descriptors=base_desc,
                baseline_metrics=base_metrics,
                round_index=0,
                seed=self.seed + seed_idx * 997,
            )
            proposals = self._collect_proposals_round_robin(ctx, selected_axes)

            admitted_for_seed = 0
            for prop in proposals:
                if admitted_for_seed >= max_per_seed:
                    break
                report = self.quality_gate.evaluate(
                    prop,
                    pack,
                    baseline_candidate=base_cand,
                    extra_probe_candidates=seed_task.probe_candidates,
                    record_if_passed=True,
                )
                if report.passed:
                    accepted.append(prop.to_generated_task(report))
                    admitted_for_seed += 1
                else:
                    rejected_log.append((prop, report))
                    rejection_counts[_classify_rejection(report)] += 1

        self.last_rejected_reports = rejected_log
        return FrontierBenchmark(
            benchmark_id=benchmark_id,
            name=benchmark_name,
            version=version,
            tasks=tuple(accepted),
            metadata={
                "mode": "generate_from_seeds",
                "seed_count": len(norm_seeds),
                "seed_spec_digests": [st.spec_digest for st in norm_seeds],
                "max_per_seed": int(max_per_seed),
                "requested_axes": [ax.value for ax in selected_axes],
                "proposer_hook_enabled": self.proposer_hook is not None,
            },
            rejected_count=len(rejected_log),
            rejection_breakdown=dict(sorted(rejection_counts.items())),
        )

    def escalate_from_feedback(
        self,
        seeds: Sequence[Spec | SeedTask],
        *,
        actor_outcomes: Sequence[Any],
        verifier_certificates: Sequence[Any],
        domain_packs: Mapping[str, DomainPack] | DomainRegistry | None = None,
        max_per_seed: int = 4,
        axes: Sequence[ChallengeAxis | str] | None = None,
        round_index: int = 1,
        benchmark_id: str | None = None,
        benchmark_name: str = "Metron-Frontier RSI Escalation Batch",
        version: str = "1.0.0",
        reset_gate_dedup: bool = False,
    ) -> FrontierBenchmark:
        """Closed-loop RSI task escalation targeting Actor shortcuts and Verifier blind spots."""
        if max_per_seed < 1:
            raise ValueError("max_per_seed must be >= 1.")
        allowed_axes = _normalize_axes(axes)
        norm_seeds = [_normalize_seed(s) for s in seeds]

        if reset_gate_dedup:
            self.quality_gate.reset_dedup()
        for st in norm_seeds:
            self.quality_gate.register_seen(st.spec)

        parsed_outcomes = [_parse_actor_outcome(o) for o in actor_outcomes]
        parsed_certs = [_parse_verifier_certificate(c) for c in verifier_certificates]

        accepted: list[GeneratedTask] = []
        rejected_log: list[tuple[TaskProposal, QualityGateReport]] = []
        rejection_counts: Counter[str] = Counter()

        for seed_idx, seed_task in enumerate(norm_seeds):
            dom_id = seed_task.domain_id
            pack = _resolve_domain_pack(dom_id, domain_packs)
            base_cand, base_desc, base_metrics = self._inspect_seed_baseline(seed_task, pack)

            # Filter outcomes and verifier certificates relevant to this seed's domain
            dom_outcomes = [
                o for o in parsed_outcomes if not o["domain_id"] or o["domain_id"] == dom_id
            ]
            dom_certs = [
                c for c in parsed_certs if not c["domain_id"] or c["domain_id"] == dom_id
            ]

            cert_by_cand = {
                c["candidate_id"]: c for c in dom_certs if c.get("candidate_id")
            }

            # Identify shortcut successes (admitted actor outcomes or surrogate-admitted designs)
            shortcut_candidates: list[dict[str, Any]] = []
            for o in dom_outcomes:
                c_cert = cert_by_cand.get(o["candidate_id"])
                is_admitted = o["admitted"] or (
                    c_cert is not None and c_cert["verdict"] == "ADMITTED"
                )
                if is_admitted or o["descriptors"] or o["raw_candidate"] is not None:
                    shortcut_candidates.append(
                        {
                            "candidate_id": o["candidate_id"] or f"actor_r{round_index}",
                            "raw_candidate": o["raw_candidate"],
                            "descriptors": o["descriptors"],
                            "metrics": o["metrics"],
                            "primary_score": o["primary_score"],
                            "admitted": is_admitted,
                            "surrogate_replaced": bool(
                                c_cert["t1_oracle_replaced"] if c_cert else False
                            ),
                        }
                    )
            # Prioritize admitted / surrogate-admitted shortcut successes first
            shortcut_candidates.sort(
                key=lambda item: (
                    0 if (item["admitted"] and item["surrogate_replaced"]) else (1 if item["admitted"] else 2)
                )
            )

            # Identify Verifier blind spots (T1 discrepancy, oracle escalations, surrogate admissions)
            verifier_blindspots: list[dict[str, Any]] = []
            taste_signals: list[dict[str, Any]] = []
            for c in dom_certs:
                is_blindspot = (
                    c["verdict"] in ("ESCALATE_TO_ORACLE", "REJECTED_T1_PHYSICS")
                    or c["t1_predicted_discrepancy_rel"] >= 0.05
                    or len(c["t1_physics_faults"]) > 0
                    or (c["verdict"] == "ADMITTED" and c["t1_oracle_replaced"])
                )
                if is_blindspot:
                    verifier_blindspots.append(c)
                if (
                    c["verdict"] == "REJECTED_T2_TASTE"
                    or len(c["t2_failed_predicates"]) > 0
                    or c["recommended_actor_target"] == "exec_policy_feasible"
                ):
                    taste_signals.append(c)

            # Dynamically prioritize challenge axes from the observed feedback signals
            priority_order: list[ChallengeAxis] = []
            if shortcut_candidates:
                priority_order.append(ChallengeAxis.ADVERSARIAL_COUNTER_SPEC)
            if verifier_blindspots:
                priority_order.append(ChallengeAxis.PHYSICS_FIDELITY_TRAP)
            if taste_signals:
                priority_order.append(ChallengeAxis.HUMAN_TASTE_CONSTRAINT)
            if any(sc["admitted"] for sc in shortcut_candidates):
                priority_order.append(ChallengeAxis.ENVELOPE_EXTRAPOLATION)
            for ax in allowed_axes:
                if ax not in priority_order:
                    priority_order.append(ax)
            effective_axes = tuple(ax for ax in priority_order if ax in allowed_axes)

            ctx = MutationContext(
                seed_spec=seed_task.spec,
                domain_pack=pack,
                baseline_candidate=base_cand,
                baseline_descriptors=base_desc,
                baseline_metrics=base_metrics,
                shortcut_candidates=tuple(shortcut_candidates),
                verifier_blindspots=tuple(verifier_blindspots),
                round_index=int(round_index),
                seed=self.seed + round_index * 10007 + seed_idx * 997,
            )
            proposals = self._collect_proposals_round_robin(ctx, effective_axes)

            admitted_for_seed = 0
            for prop in proposals:
                if admitted_for_seed >= max_per_seed:
                    break

                # Enrich proposal metadata with feedback provenance
                enriched_meta = {
                    **prop.mutation_metadata,
                    "escalation_mode": "rsi_feedback",
                    "round_index": int(round_index),
                    "prioritized_axes": [ax.value for ax in effective_axes],
                    "shortcut_candidate_ids": [
                        sc["candidate_id"] for sc in shortcut_candidates[:3]
                    ],
                    "verifier_blindspot_verdicts": [
                        b["verdict"] for b in verifier_blindspots[:3]
                    ],
                    "taste_signal_count": len(taste_signals),
                }
                enriched_prop = TaskProposal(
                    task_id=prop.task_id,
                    domain_id=prop.domain_id,
                    parent_spec_digest=prop.parent_spec_digest,
                    spec=prop.spec,
                    axis=prop.axis,
                    tier=prop.tier,
                    rationale=prop.rationale,
                    mutation_metadata=enriched_meta,
                    mutator_name=prop.mutator_name,
                    baseline_candidate=prop.baseline_candidate,
                    probe_candidates=prop.probe_candidates,
                    created_at=prop.created_at,
                )

                report = self.quality_gate.evaluate(
                    enriched_prop,
                    pack,
                    baseline_candidate=base_cand,
                    extra_probe_candidates=seed_task.probe_candidates,
                    record_if_passed=True,
                )
                if report.passed:
                    accepted.append(enriched_prop.to_generated_task(report))
                    admitted_for_seed += 1
                else:
                    rejected_log.append((enriched_prop, report))
                    rejection_counts[_classify_rejection(report)] += 1

        self.last_rejected_reports = rejected_log
        eff_bench_id = benchmark_id or f"metron-frontier-rsi-r{round_index}"
        return FrontierBenchmark(
            benchmark_id=eff_bench_id,
            name=benchmark_name,
            version=version,
            tasks=tuple(accepted),
            metadata={
                "mode": "escalate_from_feedback",
                "round_index": int(round_index),
                "seed_count": len(norm_seeds),
                "actor_outcome_count": len(parsed_outcomes),
                "verifier_certificate_count": len(parsed_certs),
                "max_per_seed": int(max_per_seed),
                "allowed_axes": [ax.value for ax in allowed_axes],
            },
            rejected_count=len(rejected_log),
            rejection_breakdown=dict(sorted(rejection_counts.items())),
        )
