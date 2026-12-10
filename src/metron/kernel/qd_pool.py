"""Layer 0/5 Micro MAP-Elites QD Incubation Grid, Sequential Paired Gate & Counterfactual LOO Audit (`<= 195` lines).

Provides:
  1. `compute_behavioral_niche` & `select_qd_incubating_occupants`: MAP-Elites intra-niche elitism + cross-niche
     diversity eviction so `INCUBATING` stepping stones cover orthogonal physical slices & failure regimes.
  2. `select_orthogonal_focus_tasks`: selects up to `max_k` failed tasks spanning maximally distinct behavioral niches.
  3. `check_sequential_paired_ratchet`: anytime-valid multi-task paired counterfactual confirmation gate (`FGT == 0`,
     `OOB == 0`, zero task regressions, one-sided exact sign confidence check).
  4. `audit_counterfactual_loo_free_riders`: flags free-rider skills with `<= 0` counterfactual marginal gain over
     same-task/same-slice no-skill baseline trajectories.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from metron.kernel.archive import RatchetDecision, _check_paired_counterfactual_invariants, _mfloat, check_inner_ratchet


def compute_behavioral_niche(
    domain_cluster: str,
    recurring_problem: str = "",
    spec: Mapping[str, Any] | None = None,
) -> str:
    """Map `(domain, physical slice, recurring_problem)` to a canonical MAP-Elites niche key."""
    dom = str(domain_cluster or "*").strip()
    sp = dict(spec or {})
    if "incidence_angle_deg" in sp or "polarization" in sp:
        th = int(round(float(sp.get("incidence_angle_deg", 0.0) or 0.0)))
        pol = str(sp.get("polarization", "TE") or "TE").upper()
        slice_tag = f"th{th}_{pol}"
    elif "pde_family" in sp or "cloak_tol" in sp:
        slice_tag = str(sp.get("pde_family") or "thermal_cloak")
    else:
        slice_tag = "default"
    prob = str(recurring_problem or "general").strip()
    return f"{dom}:{slice_tag}:{prob}"


def _inc_fitness(entry: Mapping[str, Any]) -> tuple[float, float, int]:
    mg = float(entry["incubation_min_margin"]) if isinstance(entry.get("incubation_min_margin"), (int, float)) else -1e9
    gain = float(entry.get("incubation_margin_gain") or 0.0)
    gen = int(entry.get("incubated_at_generation") or 0)
    return (mg, gain, gen)


def select_qd_incubating_occupants(
    pool: Sequence[Mapping[str, Any]],
    *,
    max_incubating: int = 3,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """MAP-Elites QD selection: 1 elite per explicit `niche_key`, then top `max_incubating` distinct niches."""
    cap = max(1, int(max_incubating))
    niche_elites: dict[str, dict[str, Any]] = {}
    evicted: list[dict[str, Any]] = []
    ordered = sorted((dict(m) for m in pool), key=_inc_fitness, reverse=True)
    for item in ordered:
        raw_niche = str(item.get("niche_key") or "").strip()
        eff_niche = raw_niche if raw_niche else f"__slot__:{item.get('branch_id')}"
        if eff_niche not in niche_elites:
            niche_elites[eff_niche] = item
        else:
            evicted.append(item)
    distinct_sorted = sorted(niche_elites.values(), key=_inc_fitness, reverse=True)
    kept = distinct_sorted[:cap]
    evicted.extend(distinct_sorted[cap:])
    return kept, evicted


def select_orthogonal_focus_tasks(
    uncovered_tasks: Sequence[Any],
    base_certs: Mapping[str, Any],
    *,
    problem_by_task: Mapping[str, str] | None = None,
    max_k: int = 1,
) -> list[Any]:
    """Pick up to `max_k` failed (or headroom) uncovered tasks maximizing MAP-Elites niche diversity."""
    k = max(1, int(max_k))
    failed = [t for t in uncovered_tasks if not bool(getattr(base_certs.get(t.task_id), "passed", True))]
    candidates = failed if failed else list(uncovered_tasks[:1])
    if len(candidates) <= 1 or k == 1:
        return candidates[:1]
    chosen: list[Any] = []
    seen_niches: set[str] = set()
    probs = dict(problem_by_task or {})
    for t in candidates:
        sp = t.metadata.get("spec") if isinstance(getattr(t, "metadata", None), Mapping) else None
        nk = compute_behavioral_niche(getattr(t, "domain_id", "*"), probs.get(t.task_id, ""), sp if isinstance(sp, Mapping) else None)
        if nk not in seen_niches:
            chosen.append(t)
            seen_niches.add(nk)
            if len(chosen) >= k:
                return chosen
    for t in candidates:
        if all(t.task_id != c.task_id for c in chosen):
            chosen.append(t)
            if len(chosen) >= k:
                break
    return chosen


def _one_sided_sign_pvalue(wins: int, losses: int) -> float:
    n = wins + losses
    if n <= 0:
        return 1.0
    if losses == 0:
        return 0.5 ** wins
    tail = sum(math.comb(n, j) for j in range(wins, n + 1))
    return float(tail) / float(2 ** n)


def check_sequential_paired_ratchet(
    paired_tasks: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
    anchor_before: Mapping[str, Mapping[str, Any]] | None = None,
    anchor_after: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    min_confirm_tasks: int = 1,
    alpha: float = 0.25,
    max_anchor_score_drop: float = 0.02,
) -> RatchetDecision:
    """Anytime-valid sequential/batch paired counterfactual Trunk ratchet across `>= 1` tasks."""
    if not paired_tasks:
        return RatchetDecision(False, "empty_paired_confirmation_window", 0, False, ("empty_window",), {})
    if len(paired_tasks) == 1 and int(min_confirm_tasks) <= 1:
        return check_inner_ratchet(paired_tasks[0][0], paired_tasks[0][1], anchor_before, anchor_after, max_anchor_score_drop=max_anchor_score_drop)

    # Check anchors once via `check_inner_ratchet` on pair 0
    anc_chk = check_inner_ratchet(
        {"passed": False, "composite_score": 0.0, "oob_count": 0},
        {"passed": True, "composite_score": 1.0, "oob_count": 0},
        anchor_before, anchor_after, max_anchor_score_drop=max_anchor_score_drop,
    )
    violations: list[str] = list(anc_chk.violations)
    fgt = anc_chk.fgt_count
    wins = losses = passes_after = 0
    delta_scores: list[float] = []
    for idx, (bm, am) in enumerate(paired_tasks):
        violations.extend(f"pair[{idx}]:{v}" for v in _check_paired_counterfactual_invariants(bm, am))
        b_ok, a_ok = bool(bm.get("passed", False)), bool(am.get("passed", False))
        passes_after += int(a_ok)
        if b_ok and not a_ok:
            losses += 1
            violations.append(f"pair[{idx}]_pass_regression")
            continue
        b_sc = _mfloat(bm, "composite_score", _mfloat(bm, "primary_score", 0.0)) or 0.0
        a_sc = _mfloat(am, "composite_score", _mfloat(am, "primary_score", 0.0)) or 0.0
        b_mg = _mfloat(bm, "min_margin", 0.0) or 0.0
        a_mg = _mfloat(am, "min_margin", 0.0) or 0.0
        dsc = a_sc - b_sc
        delta_scores.append(dsc)
        if (a_ok and not b_ok) or (a_ok and b_ok and (dsc > 1e-6 or (a_mg - b_mg) > 1e-6)):
            wins += 1
        elif dsc < -1e-4:
            losses += 1

    pval = _one_sided_sign_pvalue(wins, losses)
    mean_delta = sum(delta_scores) / max(1, len(delta_scores))
    details = {"wins": wins, "losses": losses, "n_pairs": len(paired_tasks), "sign_p": round(pval, 6), "mean_delta_score": round(mean_delta, 6)}
    if violations:
        return RatchetDecision(False, "; ".join(violations), fgt, False, tuple(violations), details)
    if passes_after == 0 or wins < max(1, int(min_confirm_tasks)):
        return RatchetDecision(False, f"insufficient_paired_wins({wins}<{min_confirm_tasks})", fgt, False, (), details)
    if len(paired_tasks) >= 3 and pval > float(alpha):
        return RatchetDecision(False, f"sequential_sign_test_not_significant(p={pval:.3f}>{alpha:.3f})", fgt, False, (), details)
    if mean_delta < -1e-9:
        return RatchetDecision(False, f"negative_mean_paired_delta({mean_delta:.4f})", fgt, False, (), details)
    return RatchetDecision(True, f"adopted_sequential_paired_ratchet(wins={wins}/{len(paired_tasks)}, p={pval:.3f})", 0, True, (), details)


def audit_counterfactual_loo_free_riders(
    skill_ids: Sequence[str],
    traces: Sequence[Any],
    *,
    min_paired_observations: int = 2,
) -> list[str]:
    """Identify free-rider skills that triggered `>= min_paired_observations` times on paired tasks with `<= 0` net gain."""
    by_task_noskill: dict[str, tuple[bool, float, int]] = {}
    by_skill_runs: dict[str, list[tuple[str, bool, float, int]]] = {sid: [] for sid in skill_ids}
    for tv in traces:
        cert = tv.read_certificate() if hasattr(tv, "read_certificate") else {}
        passed = bool(cert.get("passed") or (cert.get("oracle_report") or {}).get("passed"))
        rep = cert.get("oracle_report") if isinstance(cert.get("oracle_report"), Mapping) else cert
        mg = float(rep.get("min_margin", 0.0) if isinstance(rep.get("min_margin"), (int, float)) else 0.0)
        calls = int(cert.get("calls_used", 0) or 0)
        ws = getattr(tv, "workspace_snapshot_dir", None)
        mounted = [p.parent.name for p in (ws / "skills").glob("*/SKILL.md")] if (ws is not None and (ws / "skills").is_dir()) else []
        if not mounted:
            prev = by_task_noskill.get(tv.task_id)
            cur = (passed, mg, -calls)
            if prev is None or cur > prev:
                by_task_noskill[tv.task_id] = cur
        else:
            for sid in mounted:
                if sid in by_skill_runs:
                    by_skill_runs[sid].append((tv.task_id, passed, mg, -calls))
    free_riders: list[str] = []
    for sid, runs in by_skill_runs.items():
        paired = [(ok, mg, neg_c, by_task_noskill[tid]) for tid, ok, mg, neg_c in runs if tid in by_task_noskill]
        if len(paired) >= max(2, int(min_paired_observations)):
            if all((ok, round(mg, 5), neg_c) <= (b[0], round(b[1], 5), b[2]) for ok, mg, neg_c, b in paired):
                free_riders.append(sid)
    return sorted(free_riders)
