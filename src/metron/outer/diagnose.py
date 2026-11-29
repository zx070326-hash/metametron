"""Trace & Bottleneck Miner + SDPO/OPSD Privileged Feedback Exporter.

Deterministically routes observed episode traces and inner-harness state to ONE
bottleneck substrate axis without domain coupling or heuristic black-box magic.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from metron.core.types import (
    CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
    CORE_F04_UNQUALIFIED_OR_OUT_OF_ENVELOPE,
    CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
    utc_now_iso,
)
from metron.outer.bundle import CompiledContext, HarnessBundle
from metron.outer.multifidelity import MultiFidelityResidualDataset
from metron.outer.protocol import EpisodeOutcome

HARD_METROLOGY_FAULTS: frozenset[str] = frozenset(
    {
        CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
        CORE_F04_UNQUALIFIED_OR_OUT_OF_ENVELOPE,
        CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
        "CORE_F03",
        "CORE_F04",
        "CORE_F06",
    }
)

_SOLVER_GAP_MARKERS: tuple[str, ...] = (
    "CORE_F03",
    "CORE_F04",
    "CORE_F06",
    "MODEL_GAP",
    "ORACLE_DISAGREEMENT",
    "OUT_OF_ENVELOPE",
    "SOLVER_ACCURACY",
    "SOLVER_ERROR",
    "NUMERIC_ACCURACY",
    "NUMERIC_ERROR",
    "PRECISION_LOSS",
    "TIER0",
    "CALIBRATION_FAIL",
    "OPTIMIZATION_TARGET_SHORTFALL",
    "TARGET_SHORTFALL",
)

_ORCHESTRA_MARKERS: tuple[str, ...] = (
    "STAGNATION",
    "TIMEOUT",
    "MAX_STEPS",
    "PLANNING_FAILURE",
    "MULTI_STEP",
    "ORCHESTRATION",
    "LOOP_DETECTED",
    "SOLVER_RUNTIME_ERROR",
)

_PROCEDURAL_MARKERS: tuple[str, ...] = (
    "PROCEDURAL",
    "RUBRIC",
    "FORMAT",
    "FORMATTING",
    "SCHEMA",
    "BUDGET_WASTE",
    "PROTOCOL",
    "STYLE",
    "MISSING_FIELD",
    "POLICY",
    "INSTRUCTION",
    "CONVENTION",
    "FORMULA",
    "ROUNDING",
    "CORE_F01",
    "CORE_F02",
    "CORE_F05",
)

_CODE_SINKABLE_MARKERS: tuple[str, ...] = (
    "calc",
    "formula",
    "compound",
    "math",
    "numeric",
    "precision",
    "rounding",
    "validator",
    "checker",
    "deterministic",
    "checksum",
    "equation",
    "unit_conversion",
    "arithmetic",
    "compute",
)


_PREFLIGHT_STAGES: frozenset[str] = frozenset({"preflight", "declarative_spec_constraint"})
_QUANTITATIVE_POSTFLIGHT_STAGES: frozenset[str] = frozenset({"postflight", "tier2_robustness"})


def _count_quantitative_postflight_faults(outcomes: Sequence[EpisodeOutcome]) -> int:
    """Count quantitative physics/robustness postflight faults on structurally valid candidates.

    Domain-agnostic metadata-driven check: inspects structured Zone C `ruling_faults`
    (`stage` + `consequence`) so ANY DomainPack's quantitative postflight/robustness
    optimization failures unlock Code substrate evolution without hardcoding domain codes,
    while candidates failing preflight/schema checks still route to procedural fixes first.
    """
    count = 0
    for o in outcomes:
        if o.passed:
            continue
        priv = o.privileged_feedback if isinstance(o.privileged_feedback, Mapping) else {}
        raw_rf = priv.get("ruling_faults")
        if not isinstance(raw_rf, Sequence) or isinstance(raw_rf, (str, bytes)):
            continue
        ruling_dicts = [rf for rf in raw_rf if isinstance(rf, Mapping)]
        if not ruling_dicts:
            continue
        has_preflight_block = any(
            str(rf.get("stage", "")).strip().lower() in _PREFLIGHT_STAGES
            or str(rf.get("code", "")).strip().upper().startswith(("CORE_F01", "CORE_F02"))
            for rf in ruling_dicts
        )
        if has_preflight_block:
            continue
        for rf in ruling_dicts:
            stage = str(rf.get("stage", "")).strip().lower()
            consequence = str(rf.get("consequence", "")).strip().upper()
            code = str(rf.get("code", "")).strip().upper()
            if (
                stage in _QUANTITATIVE_POSTFLIGHT_STAGES
                and consequence == "WRONG_SIZE"
                and not is_hard_metrology_fault(code)
            ):
                count += 1
    return count


def is_hard_metrology_fault(code: str) -> bool:
    u = code.strip().upper()
    return u in HARD_METROLOGY_FAULTS or u.startswith(("CORE_F03", "CORE_F04", "CORE_F06"))


def is_solver_gap_fault(code: str) -> bool:
    u = code.strip().upper()
    return any(m in u for m in _SOLVER_GAP_MARKERS)


def is_orchestra_fault(code: str) -> bool:
    u = code.strip().upper()
    return any(m in u for m in _ORCHESTRA_MARKERS)


def is_procedural_fault(code: str) -> bool:
    u = code.strip().upper()
    return any(m in u for m in _PROCEDURAL_MARKERS)


def is_code_sinkable_pattern(
    *,
    signature: str,
    fault_codes: Sequence[str] = (),
    lessons: Sequence[str] = (),
    metadata_list: Sequence[Mapping[str, Any]] = (),
) -> bool:
    """Return True if a recurring pattern can be sunk into a deterministic code/lib/*.py helper."""
    for meta in metadata_list:
        if meta.get("code_sinkable") is True:
            return True
        if meta.get("code_sinkable") is False:
            return False
    haystack = " ".join(
        [signature.lower(), *(f.lower() for f in fault_codes), *(s.lower() for s in lessons)]
    )
    return any(marker in haystack for marker in _CODE_SINKABLE_MARKERS)


def _outcome_domain(outcome: EpisodeOutcome) -> str:
    dom = outcome.extra.get("domain")
    if dom:
        return str(dom).strip().lower()
    dom = outcome.privileged_feedback.get("domain")
    if dom:
        return str(dom).strip().lower()
    dom = outcome.privileged_feedback.get("domain_pack_id")
    if dom:
        return str(dom).strip().lower()
    return ""


def _outcome_signature(outcome: EpisodeOutcome) -> str:
    sig = outcome.privileged_feedback.get("signature") or outcome.extra.get("signature")
    if sig:
        return str(sig).strip()
    if outcome.faults:
        return "+".join(sorted(set(outcome.faults)))
    return ""


@dataclass(frozen=True)
class BottleneckDiagnosis:
    dominant_route: str
    reason: str
    fault_counts: dict[str, int]
    recurring_signatures: dict[str, list[str]]
    unused_triggers: tuple[str, ...]
    zombie_tools: tuple[str, ...]
    always_utilization_ratio: float
    evidence_task_ids: tuple[str, ...]
    recommended_axis: str
    allowed_axes: tuple[str, ...] = ()
    episode_window_size: int = 0
    recommended_tool_kind: str | None = None
    multifidelity_residual_summary: dict[str, Any] | None = None
    train_evidence: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _summarize_train_evidence(outcomes: Sequence[EpisodeOutcome]) -> tuple[dict[str, Any], ...]:
    """Extract compact, strictly train-only evidence from EpisodeOutcomes for Meta-Proposer."""
    items: list[dict[str, Any]] = []
    for o in outcomes[-8:]:
        priv = o.privileged_feedback if isinstance(o.privileged_feedback, Mapping) else {}
        ruling_msgs: list[str] = []
        raw_rf = priv.get("ruling_faults")
        if isinstance(raw_rf, Sequence) and not isinstance(raw_rf, (str, bytes)):
            for rf in raw_rf[:5]:
                if isinstance(rf, Mapping):
                    code = str(rf.get("code", ""))
                    msg = str(rf.get("message", ""))[:240]
                    ruling_msgs.append(f"{code}: {msg}" if code else msg)
        sec_items = [
            (str(k), round(float(v), 6))
            for k, v in list(o.secondary_metrics.items())[:10]
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        ]
        mf_pairs: list[dict[str, Any]] = []
        raw_mf = priv.get("multifidelity_residuals")
        if isinstance(raw_mf, Sequence) and not isinstance(raw_mf, (str, bytes)):
            for r in raw_mf[:4]:
                if isinstance(r, Mapping):
                    mf_pairs.append(
                        {
                            "low_tier": r.get("low_tier"),
                            "high_tier": r.get("high_tier"),
                            "low_primary": r.get("low_primary"),
                            "high_primary": r.get("high_primary"),
                            "primary_rel_diff": r.get("primary_rel_diff"),
                            "has_core_f06": r.get("has_core_f06"),
                            "descriptors": dict(r.get("descriptors") or {})
                            if isinstance(r.get("descriptors"), Mapping)
                            else {},
                        }
                    )
        entry: dict[str, Any] = {
            "task_id": o.task_id,
            "domain": _outcome_domain(o),
            "passed": bool(o.passed),
            "primary_score": float(o.primary_score),
            "higher_is_better": bool(o.higher_is_better),
            "target_primary": priv.get("target_primary"),
            "admission_status": priv.get("admission_status"),
            "faults": list(o.faults),
            "ruling_messages": ruling_msgs,
            "runtime_error": priv.get("runtime_error"),
            "oracle_calls": int(o.cost.oracle_calls),
            "forge_and_qual_calls": int(o.cost.forge_and_qual_calls),
            "wall_sec": round(float(o.cost.wall_sec), 3),
            "secondary_metrics": dict(sec_items),
        }
        if mf_pairs:
            entry["multifidelity_residual_pairs"] = mf_pairs
        items.append(entry)
    return tuple(items)


def _extract_outcome_residual_dataset(
    outcomes: Sequence[EpisodeOutcome],
) -> MultiFidelityResidualDataset | None:
    rows: list[Mapping[str, Any]] = []
    for o in outcomes:
        raw_rows = o.privileged_feedback.get("multifidelity_residuals")
        if isinstance(raw_rows, Sequence) and not isinstance(raw_rows, (str, bytes)):
            for item in raw_rows:
                if isinstance(item, Mapping) and "candidate_digest" in item:
                    rows.append(item)
    if not rows:
        return None
    return MultiFidelityResidualDataset.from_dicts(rows)


def diagnose(
    bundle: HarnessBundle,
    outcomes: Sequence[EpisodeOutcome],
    *,
    always_cap_warn_ratio: float = 0.85,
    min_unused_triggers_for_prune: int = 2,
    min_recurrence: int = 2,
    residual_dataset: MultiFidelityResidualDataset | None = None,
) -> BottleneckDiagnosis:
    """Mine recent EpisodeOutcomes + bundle state and route to ONE dominant bottleneck axis."""
    window_size = len(outcomes)
    train_evidence = _summarize_train_evidence(outcomes)
    always_text = bundle.read_always()
    always_utilization_ratio = len(always_text) / float(max(bundle.max_always_chars, 1))

    effective_residual_dataset = (
        residual_dataset
        if residual_dataset is not None
        else _extract_outcome_residual_dataset(outcomes)
    )
    residual_summary: dict[str, Any] | None = (
        effective_residual_dataset.summary()
        if effective_residual_dataset is not None
        else None
    )
    needs_residual_corrector = bool(
        residual_summary is not None and residual_summary.get("needs_residual_corrector")
    )

    # 1. Fault census & failed episodes
    fault_counter: Counter[str] = Counter()
    failed_outcomes: list[EpisodeOutcome] = []
    failed_attempts_by_task: Counter[str] = Counter()
    used_artifacts_window: set[str] = set()

    for o in outcomes:
        used_artifacts_window.update(o.artifacts_used)
        if not o.passed:
            failed_outcomes.append(o)
            failed_attempts_by_task[o.task_id] += 1
        for f in o.faults:
            fault_counter[f] += 1

    # 2. Detect unused triggers across the observed episode window
    triggers = bundle.load_triggers()
    unused_triggers: list[str] = []
    if window_size > 0:
        for card in triggers:
            loaded_key = f"trigger:{card.trigger_id}"
            used_in_window = (
                loaded_key in used_artifacts_window or card.trigger_id in used_artifacts_window
            )
            if not used_in_window and (card.hits == 0 or window_size >= min_recurrence):
                unused_triggers.append(card.trigger_id)

    # 3. Detect zombie tools (negative cumulative oracle saved / CPG)
    zombie_tools: list[str] = []
    for tool in bundle.load_tools_index():
        if tool.cumulative_oracle_saved < 0.0:
            zombie_tools.append(tool.tool_digest)

    # 4. Cluster signatures across episodic memory + current failed outcomes
    episodic_entries = bundle.load_episodic()
    existing_lib_modules = set(bundle.list_lib_modules())

    sig_tasks: dict[str, set[str]] = defaultdict(set)
    sig_domains: dict[str, set[str]] = defaultdict(set)
    sig_faults: dict[str, set[str]] = defaultdict(set)
    sig_lessons: dict[str, list[str]] = defaultdict(list)
    sig_metas: dict[str, list[Mapping[str, Any]]] = defaultdict(list)

    for e in episodic_entries:
        if not e.signature:
            continue
        if e.task_id:
            sig_tasks[e.signature].add(e.task_id)
        if e.domain:
            sig_domains[e.signature].add(e.domain.strip().lower())
        sig_faults[e.signature].update(e.fault_codes)
        if e.lesson:
            sig_lessons[e.signature].append(e.lesson)
        if e.metadata:
            sig_metas[e.signature].append(e.metadata)

    for o in failed_outcomes:
        sig = _outcome_signature(o)
        if not sig:
            continue
        sig_tasks[sig].add(o.task_id)
        dom = _outcome_domain(o)
        if dom:
            sig_domains[sig].add(dom)
        sig_faults[sig].update(o.faults)
        if isinstance(o.privileged_feedback, Mapping):
            sig_metas[sig].append(o.privileged_feedback)

    recurring_signatures: dict[str, list[str]] = {
        sig: sorted(tids)
        for sig, tids in sorted(sig_tasks.items())
        if len(tids) >= min_recurrence
    }

    # Check if any recurring episodic signature is code-sinkable and not already sunk
    sinkable_sigs: list[str] = []
    episodic_sigs = {e.signature for e in episodic_entries if e.signature}
    for sig, tids in recurring_signatures.items():
        if sig not in episodic_sigs:
            continue
        already_sunk = any(
            (mod in sig.lower()) or (sig.lower() in mod)
            for mod in existing_lib_modules
        )
        if already_sunk:
            continue
        if is_code_sinkable_pattern(
            signature=sig,
            fault_codes=sorted(sig_faults[sig]),
            lessons=sig_lessons[sig],
            metadata_list=sig_metas[sig],
        ):
            sinkable_sigs.append(sig)

    evidence_task_ids = tuple(
        dict.fromkeys(
            [o.task_id for o in failed_outcomes]
            if failed_outcomes
            else [o.task_id for o in outcomes]
        )
    )

    # 5. Deterministic bottleneck routing
    hard_metrology_count = sum(
        cnt for code, cnt in fault_counter.items() if is_hard_metrology_fault(code)
    )
    solver_gap_count = sum(
        cnt for code, cnt in fault_counter.items() if is_solver_gap_fault(code)
    )
    orchestra_fault_count = sum(
        cnt for code, cnt in fault_counter.items() if is_orchestra_fault(code)
    )
    procedural_fault_count = sum(
        cnt for code, cnt in fault_counter.items() if is_procedural_fault(code)
    )
    quantitative_postflight_count = _count_quantitative_postflight_faults(outcomes)
    repeated_same_task_failures = [
        tid for tid, cnt in failed_attempts_by_task.items() if cnt >= min_recurrence
    ]

    has_core_f06 = any(
        code.strip().upper().startswith("CORE_F06") for code in fault_counter
    )

    # Route 1a: Active multi-fidelity residual gap requiring a residual corrector surrogate
    if needs_residual_corrector and residual_summary is not None:
        return BottleneckDiagnosis(
            dominant_route="code_physics_or_tool",
            reason=(
                f"Multi-fidelity residual discrepancy detected "
                f"(n_pairs={residual_summary['n_pairs']}, "
                f"n_core_f06={residual_summary['n_core_f06']}, "
                f"max_abs_rel_diff={residual_summary['max_abs_rel_diff']:.4f}); "
                "route to Code substrate surrogate residual corrector / tool evolution."
            ),
            fault_counts=dict(fault_counter),
            recurring_signatures=recurring_signatures,
            unused_triggers=tuple(unused_triggers),
            zombie_tools=tuple(zombie_tools),
            always_utilization_ratio=always_utilization_ratio,
            evidence_task_ids=evidence_task_ids,
            recommended_axis="code_tool",
            allowed_axes=("code_tool", "code_lib"),
            episode_window_size=window_size,
            recommended_tool_kind="surrogate",
            multifidelity_residual_summary=residual_summary,
            train_evidence=train_evidence,
        )

    # Route 1b: Hard metrology / model-gap faults (CORE_F03 / CORE_F04 / CORE_F06)
    if hard_metrology_count > 0:
        return BottleneckDiagnosis(
            dominant_route="code_tool",
            reason=(
                "Zone C metrology fault (CORE_F03/CORE_F04/CORE_F06) detected; "
                "route to Code substrate tool forging/qualification."
            ),
            fault_counts=dict(fault_counter),
            recurring_signatures=recurring_signatures,
            unused_triggers=tuple(unused_triggers),
            zombie_tools=tuple(zombie_tools),
            always_utilization_ratio=always_utilization_ratio,
            evidence_task_ids=evidence_task_ids,
            recommended_axis="code_tool",
            allowed_axes=("code_tool", "code_lib"),
            episode_window_size=window_size,
            recommended_tool_kind=("surrogate" if has_core_f06 else None),
            multifidelity_residual_summary=residual_summary,
            train_evidence=train_evidence,
        )

    # Route 2: Code-sinkable recurring episodic pattern with shrinkable context -> metabolism_sink
    if sinkable_sigs and bundle.context_total_chars() > 0:
        return BottleneckDiagnosis(
            dominant_route="metabolism_sink",
            reason=(
                f"Recurring code-sinkable episodic signature(s) {sinkable_sigs} across "
                f">={min_recurrence} distinct tasks; sink deterministic code into code/lib/ and shrink context."
            ),
            fault_counts=dict(fault_counter),
            recurring_signatures=recurring_signatures,
            unused_triggers=tuple(unused_triggers),
            zombie_tools=tuple(zombie_tools),
            always_utilization_ratio=always_utilization_ratio,
            evidence_task_ids=tuple(
                sorted({tid for s in sinkable_sigs for tid in recurring_signatures[s]})
            ),
            recommended_axis="metabolism_sink",
            allowed_axes=("metabolism_sink", "code_lib"),
            episode_window_size=window_size,
            multifidelity_residual_summary=residual_summary,
            train_evidence=train_evidence,
        )

    # Route 3: Context bloat / unused triggers / zombie tools -> metabolism_prune
    if (
        always_utilization_ratio > always_cap_warn_ratio
        or len(unused_triggers) >= min_unused_triggers_for_prune
        or len(zombie_tools) >= 1
    ):
        reasons: list[str] = []
        if always_utilization_ratio > always_cap_warn_ratio:
            reasons.append(
                f"always.md utilization {always_utilization_ratio:.0%} > {always_cap_warn_ratio:.0%}"
            )
        if len(unused_triggers) >= min_unused_triggers_for_prune:
            reasons.append(f"{len(unused_triggers)} unused trigger(s): {unused_triggers}")
        if zombie_tools:
            reasons.append(f"{len(zombie_tools)} zombie tool(s): {zombie_tools}")
        return BottleneckDiagnosis(
            dominant_route="metabolism_prune",
            reason="Metabolic bloat detected (" + "; ".join(reasons) + "); prune before adding more state.",
            fault_counts=dict(fault_counter),
            recurring_signatures=recurring_signatures,
            unused_triggers=tuple(unused_triggers),
            zombie_tools=tuple(zombie_tools),
            always_utilization_ratio=always_utilization_ratio,
            evidence_task_ids=evidence_task_ids,
            recommended_axis="metabolism_prune",
            allowed_axes=("metabolism_prune",),
            episode_window_size=window_size,
            multifidelity_residual_summary=residual_summary,
            train_evidence=train_evidence,
        )

    # Route 4: Non-CORE solver/numeric accuracy/model-gap fault dominates
    if solver_gap_count > 0 and solver_gap_count >= procedural_fault_count and solver_gap_count >= orchestra_fault_count:
        return BottleneckDiagnosis(
            dominant_route="code_tool",
            reason="Numeric/solver accuracy or model-gap fault dominates; route to code_tool / code_lib.",
            fault_counts=dict(fault_counter),
            recurring_signatures=recurring_signatures,
            unused_triggers=tuple(unused_triggers),
            zombie_tools=tuple(zombie_tools),
            always_utilization_ratio=always_utilization_ratio,
            evidence_task_ids=evidence_task_ids,
            recommended_axis="code_tool",
            allowed_axes=("code_tool", "code_lib"),
            episode_window_size=window_size,
            multifidelity_residual_summary=residual_summary,
            train_evidence=train_evidence,
        )

    # Route 4b: Quantitative postflight / Tier-2 robustness WRONG_SIZE failures on structurally
    # valid candidates (0 preflight/schema faults). Unlocks Code substrate evolution (code_lib /
    # code_tool) while also permitting targeted context_trigger margin guards so neither domain
    # postflight thresholds nor CORE_F05 get trapped in prose-only Route 6.
    if quantitative_postflight_count > 0 and orchestra_fault_count == 0:
        return BottleneckDiagnosis(
            dominant_route="code_lib",
            reason=(
                f"Quantitative postflight/robustness WRONG_SIZE fault(s) detected "
                f"(count={quantitative_postflight_count}) on structurally feasible candidate(s); "
                "unlock code_lib / code_tool optimization evolution alongside context_trigger."
            ),
            fault_counts=dict(fault_counter),
            recurring_signatures=recurring_signatures,
            unused_triggers=tuple(unused_triggers),
            zombie_tools=tuple(zombie_tools),
            always_utilization_ratio=always_utilization_ratio,
            evidence_task_ids=evidence_task_ids,
            recommended_axis="code_lib",
            allowed_axes=("code_lib", "code_tool", "context_trigger"),
            episode_window_size=window_size,
            multifidelity_residual_summary=residual_summary,
            train_evidence=train_evidence,
        )

    # Route 5: Stagnation / timeout / multi-step planning failure / repeated failures on same task
    if orchestra_fault_count > 0 or (
        repeated_same_task_failures and procedural_fault_count == 0
    ):
        return BottleneckDiagnosis(
            dominant_route="code_orchestra",
            reason=(
                "Stagnation, timeout, or repeated multi-attempt failure despite valid tools/context; "
                "route to code_orchestra (code/solve.py)."
            ),
            fault_counts=dict(fault_counter),
            recurring_signatures=recurring_signatures,
            unused_triggers=tuple(unused_triggers),
            zombie_tools=tuple(zombie_tools),
            always_utilization_ratio=always_utilization_ratio,
            evidence_task_ids=evidence_task_ids,
            recommended_axis="code_orchestra",
            allowed_axes=("code_orchestra",),
            episode_window_size=window_size,
            multifidelity_residual_summary=residual_summary,
            train_evidence=train_evidence,
        )

    # Route 6: Procedural / rubric / formatting / budget-waste / general failure -> Context tiering
    if failed_outcomes or procedural_fault_count > 0:
        # Determine whether the active failed pattern is universal (>=2 domains),
        # recurring (>=2 tasks in a domain), or first occurrence.
        active_sigs = [
            _outcome_signature(o) for o in failed_outcomes if _outcome_signature(o)
        ]
        max_domains = max((len(sig_domains[s]) for s in active_sigs), default=0)
        max_tasks = max((len(sig_tasks[s]) for s in active_sigs), default=0)

        if max_domains >= 2:
            axis = "context_always"
            allowed = ("context_always", "context_trigger")
            reason = (
                "Universal procedural/rubric fault recurring across >=2 domains; "
                "distill concise invariant into context/always.md."
            )
        elif max_tasks >= min_recurrence:
            axis = "context_trigger"
            allowed = ("context_trigger", "context_episodic")
            reason = (
                f"Procedural/rubric fault recurred across >={min_recurrence} distinct tasks; "
                "promote to selective context/triggers/ card."
            )
        else:
            axis = "context_episodic"
            allowed = ("context_episodic", "context_trigger")
            reason = (
                "First-occurrence procedural/rubric mistake; record evidence-backed lesson "
                "in context/episodic.jsonl."
            )
        return BottleneckDiagnosis(
            dominant_route=axis,
            reason=reason,
            fault_counts=dict(fault_counter),
            recurring_signatures=recurring_signatures,
            unused_triggers=tuple(unused_triggers),
            zombie_tools=tuple(zombie_tools),
            always_utilization_ratio=always_utilization_ratio,
            evidence_task_ids=evidence_task_ids,
            recommended_axis=axis,
            allowed_axes=allowed,
            episode_window_size=window_size,
            multifidelity_residual_summary=residual_summary,
            train_evidence=train_evidence,
        )

    # Route 7: Healthy — all passed, no metabolic bloat
    return BottleneckDiagnosis(
        dominant_route="healthy",
        reason="All evaluated episodes passed with no metabolic bloat.",
        fault_counts=dict(fault_counter),
        recurring_signatures=recurring_signatures,
        unused_triggers=tuple(unused_triggers),
        zombie_tools=tuple(zombie_tools),
        always_utilization_ratio=always_utilization_ratio,
        evidence_task_ids=evidence_task_ids,
        recommended_axis="none",
        allowed_axes=(),
        episode_window_size=window_size,
        multifidelity_residual_summary=residual_summary,
        train_evidence=train_evidence,
    )


def export_sdpo_record(
    path: Path | str,
    outcome: EpisodeOutcome,
    diagnosis: BottleneckDiagnosis | None,
    compiled_context: CompiledContext | None,
) -> dict[str, Any]:
    """Append one structured SDPO/OPSD privileged feedback JSONL record for Stage-2 distillation."""
    out_path = Path(path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    loaded_artifacts = (
        list(compiled_context.loaded_artifact_ids)
        if compiled_context is not None
        else list(outcome.artifacts_used)
    )
    record: dict[str, Any] = {
        "task_id": outcome.task_id,
        "gen_id": outcome.gen_id,
        "bundle_digest": outcome.bundle_digest,
        "domain": _outcome_domain(outcome),
        "passed": bool(outcome.passed),
        "primary_score": float(outcome.primary_score),
        "higher_is_better": bool(outcome.higher_is_better),
        "faults": list(outcome.faults),
        "privileged_feedback": dict(outcome.privileged_feedback),
        "bottleneck_route": diagnosis.dominant_route if diagnosis is not None else None,
        "recommended_tool_kind": (
            diagnosis.recommended_tool_kind if diagnosis is not None else None
        ),
        "multifidelity_residual_summary": (
            dict(diagnosis.multifidelity_residual_summary)
            if diagnosis is not None and diagnosis.multifidelity_residual_summary is not None
            else None
        ),
        "loaded_artifacts": loaded_artifacts,
        "cost": outcome.cost.to_dict(),
        "recorded_at": utc_now_iso(),
    }
    with out_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
    return record
