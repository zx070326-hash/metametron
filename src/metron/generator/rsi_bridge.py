"""3-Layer RSI Bridge (`src/metron/generator/rsi_bridge.py`).

Decouples `OpenWorldTask` (which stays 100% method-neutral with zero Metron imports or jargon
inside `verify.py` and `problem_statement`) from Metron v2's 3-Layer Dual-Evolution RSI
(`Human -> Verifier (T1/T2/T3) -> Actor`), providing clean bidirectional adapters:
  1. `open_world_eval_to_candidate_record(...)`: converts any isolated `verify(candidate)` report
     (with its `metrics`, `descriptors`, `margins`, and `fidelity_diagnostics`) directly into a
     `metron.verifier.schema.CandidateRecord` ready for `HybridVerifier` and `DualEvolutionLoop`.
  2. `extract_rsi_alignment_summary(task)`: summarizes a task's T1 multi-fidelity gap,
     T2 manufacturability/taste descriptors, and T3 multi-objective trade-off axes.
  3. `build_rsi_escalation_plan(task, actor_outcomes, verifier_certificates)`: translates
     Actor breakthroughs (shortcut/strong solutions) and Verifier blind spots (T1 fidelity
     discrepancies or newly distilled T2 human-taste predicates) into concrete next-round
     `HardnessConfig` + `incumbent_witness` + taste-overlay instructions for Generator v2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

from metron.core.digest import content_digest
from metron.core.types import (
    CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
    fidelity_tier_rank,
)
from metron.generator.engines.base import HardnessConfig
from metron.generator.schema import OpenWorldTask
from metron.verifier.schema import CandidateRecord


def _obj_get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def open_world_eval_to_candidate_record(
    task: OpenWorldTask,
    candidate: Mapping[str, Any],
    verify_result: Mapping[str, Any],
    *,
    candidate_id: str | None = None,
    oracle_fidelity_tier: str = "reference",
    oracle_discrepancy_rel: float | None = None,
) -> CandidateRecord:
    """Convert an open-world candidate & `verify(candidate)` report into a `CandidateRecord`.

    Semantics aligned with `metron.verifier.hybrid.HybridVerifier`:
      - When `oracle_fidelity_tier` is an exact/reference tier (`fidelity_tier_rank >= 2`),
        `verify.py` IS the exact physics oracle, so its own unexplained discrepancy against
        itself defaults to `0.0` (preventing false `REJECTED_T1_PHYSICS` / `CORE_F06` on
        passing exact-oracle witnesses!), while the matched low-fidelity surrogate reality
        gap is preserved in `metadata["low_fid_surrogate_discrepancy_rel"]` and
        `metadata["fidelity_diagnostics"]` for T1 calibration & residual modeling.
      - When `oracle_fidelity_tier` is a surrogate/low-fidelity tier (`rank < 2`),
        `oracle_discrepancy_rel` defaults to `fidelity_diagnostics["rel_discrepancy"]`
        so `HybridVerifier` routes high-mirage surrogates to `ESCALATE_TO_ORACLE`.
    """
    rep = verify_result.get("report") if isinstance(verify_result.get("report"), Mapping) else verify_result
    if not isinstance(rep, Mapping):
        rep = {}

    cid = candidate_id or content_digest(
        {"task_id": task.task_id, "candidate": dict(candidate)},
        prefix="owcand",
    )

    raw_metrics = rep.get("metrics") or {}
    clean_metrics: dict[str, float] = {}
    for k, v in raw_metrics.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            clean_metrics[str(k)] = float(v)
    raw_margins = rep.get("margins") or {}
    for k, v in raw_margins.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            clean_metrics[f"margin_{k}"] = float(v)

    descriptors = dict(rep.get("descriptors") or {})
    if not descriptors:
        # Fallback: lift scalar/string candidate fields as descriptors
        for k, v in candidate.items():
            if isinstance(v, (int, float, str, bool)):
                descriptors[str(k)] = v

    fdiag = rep.get("fidelity_diagnostics") if isinstance(rep.get("fidelity_diagnostics"), Mapping) else {}
    rel_disc_raw = fdiag.get("rel_discrepancy", 0.0)
    low_fid_disc_rel = (
        float(rel_disc_raw)
        if isinstance(rel_disc_raw, (int, float))
        and not isinstance(rel_disc_raw, bool)
        and math.isfinite(float(rel_disc_raw))
        else 0.0
    )

    if oracle_discrepancy_rel is not None:
        resolved_disc_rel = (
            float(oracle_discrepancy_rel)
            if math.isfinite(float(oracle_discrepancy_rel))
            else 0.0
        )
    elif fidelity_tier_rank(oracle_fidelity_tier) >= 2:
        # Exact reference verifier evaluation has zero unexplained error against itself
        resolved_disc_rel = 0.0
    else:
        # Fast surrogate evaluation inherits the observed low-fid vs high-fid discrepancy
        resolved_disc_rel = low_fid_disc_rel

    passed = bool(rep.get("passed", False))
    min_margin_raw = rep.get("min_margin")
    min_margin = (
        float(min_margin_raw)
        if isinstance(min_margin_raw, (int, float)) and not isinstance(min_margin_raw, bool) and math.isfinite(float(min_margin_raw))
        else (-1.0 if not passed else 0.0)
    )
    primary_raw = rep.get("primary_score")
    primary_score = (
        float(primary_raw)
        if isinstance(primary_raw, (int, float)) and not isinstance(primary_raw, bool) and math.isfinite(float(primary_raw))
        else 0.0
    )

    faults: list[dict[str, Any]] = []
    if not passed:
        for reason in rep.get("reasons", ()) or ():
            faults.append({"code": "OW_CONSTRAINT_FAIL", "message": str(reason)})
        if not faults:
            faults.append({"code": "OW_CONSTRAINT_FAIL", "message": f"min_margin={min_margin:.4f}"})
    if fdiag and fdiag.get("low_fid_would_pass") is True and not passed:
        faults.append(
            {
                "code": CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
                "mechanism": str(fdiag.get("mechanism", "")),
                "rel_discrepancy": low_fid_disc_rel,
            }
        )

    return CandidateRecord(
        candidate_id=cid,
        task_id=task.task_id,
        domain_id=task.subdomain,
        descriptors=descriptors,
        metrics=clean_metrics,
        primary_score=primary_score,
        physics_faults=tuple(faults),
        oracle_fidelity_tier=oracle_fidelity_tier,
        oracle_discrepancy_rel=resolved_disc_rel,
        perturbed_feasible=passed,
        metadata={
            "task_digest": task.task_digest,
            "tier": task.tier.value,
            "min_margin": min_margin,
            "low_fid_surrogate_discrepancy_rel": low_fid_disc_rel,
            "fidelity_diagnostics": dict(fdiag),
            "raw_candidate": dict(candidate),
        },
    )


def extract_rsi_alignment_summary(task: OpenWorldTask) -> dict[str, Any]:
    """Inspect a task's witness report to audit its alignment with 3-Layer RSI (T1/T2/T3)."""
    wrep = task.witness_report or {}
    fdiag = wrep.get("fidelity_diagnostics") if isinstance(wrep.get("fidelity_diagnostics"), Mapping) else {}
    descs = wrep.get("descriptors") if isinstance(wrep.get("descriptors"), Mapping) else {}
    margins = wrep.get("margins") if isinstance(wrep.get("margins"), Mapping) else {}
    rel_disc = fdiag.get("rel_discrepancy")
    has_t1 = bool(fdiag and isinstance(rel_disc, (int, float)) and float(rel_disc) > 0.01)
    has_t2 = len(descs) >= 2
    has_t3 = len(margins) >= 4
    return {
        "task_id": task.task_id,
        "subdomain": task.subdomain,
        "t1_multifidelity_present": has_t1,
        "t1_mechanism": fdiag.get("mechanism"),
        "t1_rel_discrepancy": float(rel_disc) if isinstance(rel_disc, (int, float)) else None,
        "t2_descriptor_keys": sorted(str(k) for k in descs.keys()),
        "t3_coupled_constraint_count": len(margins),
        "rsi_fully_aligned": bool(has_t1 and has_t2 and has_t3),
    }


@dataclass(frozen=True)
class RSIEscalationPlan:
    """Actionable escalation plan translating Layer 2/3 RSI signals into a next-round task spec."""

    parent_task_id: str
    family_id: str
    next_hardness: HardnessConfig
    incumbent_witness: dict[str, Any] | None
    trigger_reasons: tuple[str, ...]
    taste_predicate_hints: tuple[dict[str, Any], ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


def build_rsi_escalation_plan(
    task: OpenWorldTask,
    *,
    actor_outcomes: Sequence[Any] = (),
    verifier_certificates: Sequence[Any] = (),
    blindspot_signal: Any | None = None,
) -> RSIEscalationPlan:
    """Translate Actor breakthroughs, VerifierCertificate blind spots, and Layer 3 `FrontierBlindspotSignal` into a Generator v2 escalation plan."""
    raw_h = task.metadata.get("hardness") if isinstance(task.metadata, Mapping) else None
    if isinstance(raw_h, Mapping):
        base_h = HardnessConfig(
            hardness_level=int(raw_h.get("hardness_level", 2)),
            target_tightness=float(raw_h.get("target_tightness", 0.90)),
            perturbation_frac=float(raw_h.get("perturbation_frac", 0.05)),
            n_coupled_objectives=int(raw_h.get("n_coupled_objectives", 4)),
            de_cliche_seed=int(raw_h.get("de_cliche_seed", 1)),
        )
    else:
        base_h = HardnessConfig(hardness_level=2, target_tightness=0.90, perturbation_frac=0.05, n_coupled_objectives=4)

    triggers: list[str] = []
    incumbent_witness: dict[str, Any] | None = None
    best_actor_score = float(task.witness_report.get("primary_score", -1e9) or -1e9)
    any_actor_passed = False

    for out in actor_outcomes:
        passed = bool(_obj_get(out, "passed", False) or str(_obj_get(out, "verdict", "")).upper() == "ADMITTED")
        score = _obj_get(out, "primary_score")
        if score is None:
            score = _obj_get(out, "best_primary_score")
        cand = _obj_get(out, "candidate") or _obj_get(out, "best_candidate") or _obj_get(out, "raw_candidate")
        if passed:
            any_actor_passed = True
            if isinstance(cand, Mapping) and isinstance(score, (int, float)) and float(score) >= best_actor_score:
                best_actor_score = float(score)
                incumbent_witness = dict(cand)

    t1_blindspot = False
    taste_hints: list[dict[str, Any]] = []
    for cert in verifier_certificates:
        verdict = str(_obj_get(cert, "verdict", ""))
        disc = float(
            _obj_get(cert, "t1_conformal_upper_bound", None)
            or _obj_get(cert, "t1_predicted_discrepancy_rel", 0.0)
            or 0.0
        )
        if verdict in ("REJECTED_T1_PHYSICS", "ESCALATE_TO_ORACLE") or disc >= 0.08:
            t1_blindspot = True
        for pred in _obj_get(cert, "t2_failed_predicates", ()) or ():
            if isinstance(pred, Mapping):
                taste_hints.append(dict(pred))

    if blindspot_signal is not None:
        solved_ids = tuple(_obj_get(blindspot_signal, "solved_task_ids", ()) or ())
        if task.task_id in solved_ids:
            any_actor_passed = True
        dom_verdict = str(_obj_get(blindspot_signal, "dominant_verdict", ""))
        sig_disc = float(_obj_get(blindspot_signal, "max_observed_discrepancy_rel", 0.0) or 0.0)
        sig_axes = tuple(str(a) for a in (_obj_get(blindspot_signal, "recommended_generator_axes", ()) or ()))
        if dom_verdict in ("REJECTED_T1_PHYSICS", "ESCALATE_TO_ORACLE") or sig_disc >= 0.08 or "physics_fidelity_trap" in sig_axes:
            t1_blindspot = True
        if "human_taste_constraint" in sig_axes and not taste_hints:
            taste_hints.append({"source": "frontier_blindspot_signal", "axis": "human_taste_constraint"})

    next_tight = base_h.target_tightness
    next_pert = base_h.perturbation_frac
    next_level = base_h.hardness_level

    if any_actor_passed:
        triggers.append("actor_solved_frontier_tighten_pareto")
        next_tight = min(0.985, max(next_tight + 0.03, 1.0 - 0.45 * (1.0 - next_tight)))
        next_level += 1
    if incumbent_witness is not None:
        triggers.append("adopt_superior_actor_witness")
    if t1_blindspot:
        triggers.append("verifier_t1_fidelity_blindspot_expand_perturbation")
        next_pert = min(0.085, round(next_pert + 0.01, 4))
        next_level = max(next_level, base_h.hardness_level + 1)
    if taste_hints:
        triggers.append("verifier_t2_taste_predicate_tightening")

    if not triggers:
        triggers.append("standard_progressive_escalation")
        next_h = base_h.escalate()
    else:
        next_h = HardnessConfig(
            hardness_level=next_level,
            target_tightness=round(next_tight, 4),
            perturbation_frac=round(next_pert, 4),
            n_coupled_objectives=min(5, base_h.n_coupled_objectives + (1 if taste_hints else 0)),
            de_cliche_seed=base_h.de_cliche_seed + 1,
        )

    family_id = str((task.metadata or {}).get("family_id", ""))
    return RSIEscalationPlan(
        parent_task_id=task.task_id,
        family_id=family_id,
        next_hardness=next_h,
        incumbent_witness=incumbent_witness,
        trigger_reasons=tuple(triggers),
        taste_predicate_hints=tuple(taste_hints),
        metadata={"best_actor_score": best_actor_score if any_actor_passed else None},
    )
