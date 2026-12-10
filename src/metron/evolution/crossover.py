"""Direction 3 (Metron v5.2): Batch Failure-Cluster Root-Cause Synthesis & Semantic QD Branch Crossover.

Provides:
  1. `FailureClusterBrief` & `synthesize_batch_failure_clusters`: contrasts failed vs passing tasks within
     a batch grouped by `(recurring_problem, niche_key)` to synthesize root-cause violations, bottleneck
     axes, numeric spec coordinate shifts, and skill/budget differentials for `OuterHarnessOptimizer`.
  2. `CrossoverPlan` & `select_crossover_parents`: selects top 2 verifier-aligned branches across distinct
     MAP-Elites niches, identifying shared modified files (semantic merge targets where naive file grafting
     conflicts) and complementary tools/policies/skills relative to `base_v0`.
  3. `check_crossover_joint_ratchet`: Layer-0-compatible joint zero-regression ratchet requiring `FGT == 0`
     against BOTH parents' passing tasks AND anchors, `OOB == 0`, and strict union improvement.
  4. `stage_crossover_parents` & `build_crossover_prompt_context`: stages read-only parent snapshots plus
     `crossover_diff.patch` and builds a compact synthesis directive for `OuterHarnessOptimizer`.
"""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass
import difflib
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from metron.evolution.outer_harness import (
    _copy_branch_clean,
    _snapshot_tree_bytes,
    classify_recurring_problem,
)
from metron.kernel.archive import (
    MetronArchive,
    RatchetDecision,
    _check_paired_counterfactual_invariants,
    _chmod_tree_readonly,
    _mfloat,
)
from metron.kernel.qd_pool import compute_behavioral_niche

_EXCLUDED_SPEC_NUM_KEYS: frozenset[str] = frozenset({
    "seed",
    "eval_seed",
    "generation",
    "generation_index",
    "timeout_sec",
    "verifier_timeout_sec",
    "max_calls",
    "calls_used",
    "sample_count",
    "oob_count",
})

_PRIORITY_SPEC_KEYS: tuple[str, ...] = (
    "eta",
    "incidence_angle_deg",
    "f_lo",
    "f_hi",
    "r_db_max",
    "d_allowed",
    "cloak_tol",
    "band_ratio",
    "bound_proximity",
    "eta_cov",
    "eta_frontier",
    "k_r_ratio",
    "k_theta_ratio",
)


def _finite_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        f = float(val)
        if math.isfinite(f):
            return f
    return None


def _get_attr_or_key(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _cert_to_dict(cert: Any) -> dict[str, Any]:
    if cert is None:
        return {}
    if isinstance(cert, Mapping):
        return dict(cert)
    if hasattr(cert, "to_dict") and callable(cert.to_dict):
        return dict(cert.to_dict())
    return {
        "verdict": getattr(cert, "verdict", None),
        "passed": getattr(cert, "passed", False),
        "domain_id": getattr(cert, "domain_id", "*"),
        "t1_physics_faults": getattr(cert, "t1_physics_faults", ()),
        "t2_failed_predicates": getattr(cert, "t2_failed_predicates", ()),
        "t3_tradeoff_summary": getattr(cert, "t3_tradeoff_summary", ""),
        "composite_score": getattr(cert, "composite_score", None),
        "recommended_actor_target": getattr(cert, "recommended_actor_target", None),
    }


def _result_to_dict(res: Any) -> dict[str, Any]:
    if res is None:
        return {}
    if isinstance(res, Mapping):
        return dict(res)
    if hasattr(res, "to_dict") and callable(res.to_dict):
        return dict(res.to_dict())
    return {
        "task_id": getattr(res, "task_id", ""),
        "passed": getattr(res, "passed", False),
        "calls_used": getattr(res, "calls_used", 0),
        "best_min_margin": getattr(res, "best_min_margin", None),
        "best_primary_score": getattr(res, "best_primary_score", None),
        "best_report": getattr(res, "best_report", None) or {},
        "timed_out": getattr(res, "timed_out", False),
        "error": getattr(res, "error", None),
        "metadata": getattr(res, "metadata", None) or {},
    }


def _extract_task_spec(task: Any) -> dict[str, Any]:
    meta = _get_attr_or_key(task, "metadata", None)
    spec_out: dict[str, Any] = {}
    if isinstance(meta, Mapping):
        for k, v in meta.items():
            if k not in ("spec", "public_spec", "coords") and not isinstance(v, Mapping):
                spec_out[str(k)] = v
        for sub_k in ("coords", "public_spec", "spec"):
            sub = meta.get(sub_k)
            if isinstance(sub, Mapping):
                spec_out.update({str(k): v for k, v in sub.items()})
    direct_spec = _get_attr_or_key(task, "spec", None)
    if isinstance(direct_spec, Mapping):
        spec_out.update({str(k): v for k, v in direct_spec.items()})
    return spec_out


def _extract_numeric_spec(task: Any, res_d: Mapping[str, Any]) -> dict[str, float]:
    raw = _extract_task_spec(task)
    rmeta = res_d.get("metadata")
    if isinstance(rmeta, Mapping) and isinstance(rmeta.get("coords"), Mapping):
        for k, v in rmeta["coords"].items():
            raw.setdefault(str(k), v)
    nums: dict[str, float] = {}
    for k, v in raw.items():
        if k in _EXCLUDED_SPEC_NUM_KEYS:
            continue
        fv = _finite_float(v)
        if fv is not None:
            nums[str(k)] = fv
    return nums


def _extract_min_margin(res_d: Mapping[str, Any], cert_d: Mapping[str, Any]) -> float | None:
    for container, keys in (
        (res_d, ("best_min_margin", "min_margin")),
        (res_d.get("best_report") if isinstance(res_d.get("best_report"), Mapping) else {}, ("min_margin",)),
        (cert_d.get("oracle_report") if isinstance(cert_d.get("oracle_report"), Mapping) else {}, ("min_margin",)),
        (cert_d, ("min_margin",)),
    ):
        for k in keys:
            fv = _finite_float(container.get(k))
            if fv is not None:
                return fv
    rep = res_d.get("best_report") if isinstance(res_d.get("best_report"), Mapping) else cert_d.get("oracle_report")
    if isinstance(rep, Mapping) and isinstance(rep.get("margins"), Mapping):
        vals = [fv for v in rep["margins"].values() if (fv := _finite_float(v)) is not None]
        if vals:
            return min(vals)
    return None


def _extract_violations_and_axes(
    res_d: Mapping[str, Any],
    cert_d: Mapping[str, Any],
) -> tuple[list[str], list[tuple[str, float]]]:
    violations: list[str] = []
    axes: list[tuple[str, float]] = []

    rep = res_d.get("best_report") if isinstance(res_d.get("best_report"), Mapping) else {}
    if not rep and isinstance(cert_d.get("oracle_report"), Mapping):
        rep = cert_d["oracle_report"]

    for key in ("violations", "reasons"):
        items = rep.get(key)
        if isinstance(items, (list, tuple)):
            for item in items:
                s = str(item or "").strip()
                if s:
                    violations.append(s[:160])

    if bool(rep.get("blocked_by_red_line", False)):
        violations.append("blocked_by_red_line")
        axes.append(("red_line", -1.0))

    if bool(res_d.get("timed_out", False)):
        violations.append("solver_timeout")
        axes.append(("wall_clock_budget", -1.0))

    err = str(res_d.get("error") or "").strip()
    if err:
        violations.append(err[:160])

    margins = rep.get("margins") if isinstance(rep.get("margins"), Mapping) else {}
    margin_pairs: list[tuple[str, float]] = []
    for mk, mv in margins.items():
        fv = _finite_float(mv)
        if fv is not None:
            margin_pairs.append((str(mk), fv))
    margin_pairs.sort(key=lambda kv: (kv[1], kv[0]))
    neg_margins = [(k, v) for k, v in margin_pairs if v < 0.0]
    if neg_margins:
        axes.extend(neg_margins)
        worst_k, worst_v = neg_margins[0]
        if not violations:
            violations.append(f"negative_margin:{worst_k}={worst_v:.4f}")
    elif margin_pairs:
        axes.append(margin_pairs[0])

    t2_preds = cert_d.get("t2_failed_predicates") or ()
    for pred in t2_preds:
        if isinstance(pred, Mapping):
            pid = str(pred.get("predicate_id") or pred.get("checker_id") or pred.get("field") or "t2_taste").strip()
            reason = str(pred.get("reason") or pred.get("description") or "").strip()
            field = str(pred.get("field") or pid).strip()
            violations.append(f"T2:{pid}" + (f" ({reason[:90]})" if reason else ""))
            mg = _finite_float(pred.get("margin"))
            axes.append((field, mg if mg is not None else -1.0))
        else:
            s = str(pred).strip()
            if s:
                violations.append(f"T2:{s[:120]}")
                axes.append((s[:64], -1.0))

    t1_faults = cert_d.get("t1_physics_faults") or ()
    for fault in t1_faults:
        if isinstance(fault, Mapping):
            code = str(fault.get("code") or "T1_PHYSICS_FAULT").strip()
            f_reasons = fault.get("reasons")
            if isinstance(f_reasons, (list, tuple)) and f_reasons:
                for fr in f_reasons[:3]:
                    s = str(fr or "").strip()
                    if s:
                        violations.append(s[:160])
            elif fault.get("reason"):
                violations.append(f"{code}: {str(fault['reason'])[:120]}")
            elif not violations:
                violations.append(code)
            if not neg_margins:
                axes.append((str(fault.get("field") or code), -1.0))
        else:
            s = str(fault).strip()
            if s:
                violations.append(s[:160])

    verdict = str(cert_d.get("verdict") or "").strip()
    if verdict == "REJECTED_T3_PREF":
        t3_sum = str(cert_d.get("t3_tradeoff_summary") or "t3_preference_shortfall").strip()
        violations.append(f"T3:{t3_sum[:120]}")
        axes.append(("t3_preference", -0.5))
    elif verdict and not violations:
        violations.append(verdict)

    return violations, axes


@dataclass(frozen=True)
class FailureClusterBrief:
    """Compact causal synthesis of a batch failure cluster contrasted against passing tasks."""

    cluster_id: str
    recurring_problem: str
    niche_key: str
    failed_task_ids: tuple[str, ...]
    passing_contrast_task_ids: tuple[str, ...]
    common_violations: tuple[str, ...]
    bottleneck_axes: tuple[str, ...]
    spec_contrast_deltas: dict[str, dict[str, float]]
    skill_contrast: dict[str, Any]
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "recurring_problem": self.recurring_problem,
            "niche_key": self.niche_key,
            "failed_task_ids": list(self.failed_task_ids),
            "passing_contrast_task_ids": list(self.passing_contrast_task_ids),
            "common_violations": list(self.common_violations),
            "bottleneck_axes": list(self.bottleneck_axes),
            "spec_contrast_deltas": {k: dict(v) for k, v in self.spec_contrast_deltas.items()},
            "skill_contrast": dict(self.skill_contrast),
            "summary": self.summary,
        }

    def to_prompt_markdown(self, max_chars: int = 1600) -> str:
        """Render a compact, structured Markdown evidence block for `OuterHarnessOptimizer`."""
        limit = max(0, int(max_chars))
        if limit == 0:
            return ""
        f_preview = ", ".join(self.failed_task_ids[:6])
        if len(self.failed_task_ids) > 6:
            f_preview += f", +{len(self.failed_task_ids) - 6} more"
        p_preview = ", ".join(self.passing_contrast_task_ids[:6]) if self.passing_contrast_task_ids else "none"
        if len(self.passing_contrast_task_ids) > 6:
            p_preview += f", +{len(self.passing_contrast_task_ids) - 6} more"

        lines: list[str] = [
            f"### Batch Failure Cluster `{self.cluster_id}` (`{self.recurring_problem}` | `{self.niche_key}`)",
            f"- **Failed ({len(self.failed_task_ids)})**: {f_preview}",
            f"- **Passing Contrast ({len(self.passing_contrast_task_ids)})**: {p_preview}",
            f"- **Root-Cause Summary**: {self.summary}",
        ]
        if self.bottleneck_axes:
            lines.append(f"- **Bottleneck Axes**: `{', '.join(self.bottleneck_axes[:6])}`")
        if self.common_violations:
            lines.append("- **Common Violations**:")
            for v in self.common_violations[:5]:
                lines.append(f"  - {v}")
        if self.spec_contrast_deltas:
            lines.append("- **Spec Coordinate Contrast (failed vs passed mean)**:")
            for key, stats in list(self.spec_contrast_deltas.items())[:6]:
                fm = stats.get("failed_mean", 0.0)
                pm = stats.get("passed_mean", 0.0)
                dl = stats.get("delta", fm - pm)
                lines.append(f"  - `{key}`: failed={fm:.4g} vs passed={pm:.4g} (delta={dl:+.4g})")
        if self.skill_contrast:
            f_sk = self.skill_contrast.get("failed_skills") or {}
            p_sk = self.skill_contrast.get("passed_skills") or {}
            f_calls = self.skill_contrast.get("failed_mean_calls")
            p_calls = self.skill_contrast.get("passed_mean_calls")
            calls_s = (
                f"failed_mean_calls={f_calls:.2f}" + (f" vs passed_mean_calls={p_calls:.2f}" if p_calls is not None else "")
                if isinstance(f_calls, (int, float))
                else ""
            )
            lines.append(
                f"- **Skill & Budget Contrast**: failed_skills={json.dumps(f_sk, sort_keys=True)} | "
                f"passed_skills={json.dumps(p_sk, sort_keys=True)}"
                + (f" | {calls_s}" if calls_s else "")
            )
        text = "\n".join(lines)
        if len(text) <= limit:
            return text
        if limit <= 3:
            return text[:limit]
        return text[: limit - 3].rstrip() + "..."


def synthesize_batch_failure_clusters(
    tasks: Sequence[Any],
    results: Mapping[str, Any],
    certificates: Mapping[str, Any],
    *,
    skill_attributions: Mapping[str, str] = {},
    selected_skills: Mapping[str, str | None] = {},
    prob_map: Mapping[str, str] = {},
) -> list[FailureClusterBrief]:
    """Group failed batch tasks by `(recurring_problem, niche_key)` and contrast with passing tasks."""
    if not tasks:
        return []

    records: list[dict[str, Any]] = []
    for task in tasks:
        tid = str(_get_attr_or_key(task, "task_id", "") or "").strip()
        if not tid:
            continue
        dom = str(_get_attr_or_key(task, "domain_id", "*") or "*").strip()
        res_d = _result_to_dict(results.get(tid))
        cert_d = _cert_to_dict(certificates.get(tid))
        if cert_d:
            passed = bool(cert_d.get("passed", cert_d.get("verdict") == "ADMITTED"))
        else:
            passed = bool(res_d.get("passed", False))

        raw_attr = skill_attributions.get(tid)
        if isinstance(raw_attr, Mapping):
            attr_state = str(raw_attr.get("state") or "unknown")
        elif raw_attr is not None:
            attr_state = str(raw_attr)
        else:
            rmeta = res_d.get("metadata") if isinstance(res_d.get("metadata"), Mapping) else {}
            attr_state = str(rmeta.get("skill_outcome") or "not_triggered")

        if tid in selected_skills:
            sel_skill = selected_skills[tid]
        else:
            rmeta = res_d.get("metadata") if isinstance(res_d.get("metadata"), Mapping) else {}
            sel_skill = rmeta.get("active_skill_id")
        sel_skill_norm = str(sel_skill) if sel_skill else None

        spec_full = _extract_task_spec(task)
        spec_nums = _extract_numeric_spec(task, res_d)
        min_margin = _extract_min_margin(res_d, cert_d)
        calls_used = int(res_d.get("calls_used", cert_d.get("calls_used", 0)) or 0)
        rec_prob = str(prob_map.get(tid) or "").strip()
        if not rec_prob and not passed:
            rec_prob = classify_recurring_problem(
                cert_d,
                skill_attribution={"state": attr_state, "skill_id": sel_skill_norm},
            )
        niche_key = compute_behavioral_niche(dom, rec_prob if not passed else "", spec_full)
        violations, axes = _extract_violations_and_axes(res_d, cert_d) if not passed else ([], [])
        records.append({
            "task_id": tid,
            "domain_id": dom,
            "passed": passed,
            "recurring_problem": rec_prob or "physics_residual_gap",
            "niche_key": niche_key,
            "spec_nums": spec_nums,
            "min_margin": min_margin,
            "calls_used": calls_used,
            "skill": sel_skill_norm,
            "attribution": attr_state,
            "violations": violations,
            "axes": axes,
        })

    passing_all = [r for r in records if r["passed"]]
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in records:
        if not rec["passed"]:
            grouped.setdefault((rec["recurring_problem"], rec["niche_key"]), []).append(rec)

    ranked_briefs: list[tuple[tuple[int, float, str], FailureClusterBrief]] = []
    for (rec_prob, niche_key), failed_recs in grouped.items():
        failed_sorted = sorted(
            failed_recs,
            key=lambda r: (r["min_margin"] if r["min_margin"] is not None else float("inf"), r["task_id"]),
        )
        cluster_domains = {r["domain_id"] for r in failed_sorted}
        same_dom_pass = [r for r in passing_all if r["domain_id"] in cluster_domains or r["domain_id"] == "*"]
        contrast_recs = sorted(
            same_dom_pass if same_dom_pass else passing_all,
            key=lambda r: (-(r["min_margin"] if r["min_margin"] is not None else -1e9), r["task_id"]),
        )

        # Common violations ranked by frequency
        viol_counter: Counter[str] = Counter()
        for r in failed_sorted:
            for v in dict.fromkeys(r["violations"]):
                viol_counter[v] += 1
        common_violations = tuple(
            v for v, _ in sorted(viol_counter.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
        )

        # Bottleneck axes ranked by frequency then worst mean margin
        axis_vals: dict[str, list[float]] = {}
        for r in failed_sorted:
            seen_ax: dict[str, float] = {}
            for ax, mg in r["axes"]:
                if ax not in seen_ax or mg < seen_ax[ax]:
                    seen_ax[ax] = mg
            for ax, mg in seen_ax.items():
                axis_vals.setdefault(ax, []).append(mg)
        bottleneck_axes = tuple(
            ax
            for ax, _ in sorted(
                axis_vals.items(),
                key=lambda kv: (-len(kv[1]), sum(kv[1]) / len(kv[1]), kv[0]),
            )[:8]
        )

        # Numeric spec contrast across shared numeric keys
        f_key_vals: dict[str, list[float]] = {}
        for r in failed_sorted:
            for k, v in r["spec_nums"].items():
                f_key_vals.setdefault(k, []).append(v)
        p_key_vals: dict[str, list[float]] = {}
        for r in contrast_recs:
            for k, v in r["spec_nums"].items():
                p_key_vals.setdefault(k, []).append(v)

        shared_num_keys = set(f_key_vals) & set(p_key_vals)
        raw_deltas: list[tuple[tuple[int, float, str], str, dict[str, float]]] = []
        for k in shared_num_keys:
            f_mean = sum(f_key_vals[k]) / len(f_key_vals[k])
            p_mean = sum(p_key_vals[k]) / len(p_key_vals[k])
            delta = f_mean - p_mean
            rel_shift = abs(delta) / max(abs(p_mean), abs(f_mean), 1e-6)
            prio = 0 if k in _PRIORITY_SPEC_KEYS else 1
            raw_deltas.append((
                (prio, -round(rel_shift, 6), k),
                k,
                {
                    "failed_mean": round(f_mean, 6),
                    "passed_mean": round(p_mean, 6),
                    "delta": round(delta, 6),
                },
            ))
        raw_deltas.sort(key=lambda item: item[0])
        spec_contrast_deltas = {k: stats for _, k, stats in raw_deltas}

        # Skill & budget contrast
        f_skills = Counter(r["skill"] or "<none>" for r in failed_sorted)
        p_skills = Counter(r["skill"] or "<none>" for r in contrast_recs)
        f_attrs = Counter(r["attribution"] for r in failed_sorted)
        p_attrs = Counter(r["attribution"] for r in contrast_recs)
        f_real_skills = {r["skill"] for r in failed_sorted if r["skill"]}
        p_real_skills = {r["skill"] for r in contrast_recs if r["skill"]}
        f_mean_calls = round(sum(r["calls_used"] for r in failed_sorted) / len(failed_sorted), 3)
        p_mean_calls = (
            round(sum(r["calls_used"] for r in contrast_recs) / len(contrast_recs), 3)
            if contrast_recs
            else None
        )
        skill_contrast: dict[str, Any] = {
            "failed_skills": dict(sorted(f_skills.items())),
            "passed_skills": dict(sorted(p_skills.items())),
            "failed_attributions": dict(sorted(f_attrs.items())),
            "passed_attributions": dict(sorted(p_attrs.items())),
            "failed_only_skills": sorted(f_real_skills - p_real_skills),
            "passed_only_skills": sorted(p_real_skills - f_real_skills),
            "failed_mean_calls": f_mean_calls,
            "passed_mean_calls": p_mean_calls,
        }

        numeric_margins = [r["min_margin"] for r in failed_sorted if r["min_margin"] is not None]
        worst_mg = min(numeric_margins) if numeric_margins else float("inf")
        worst_mg_str = f"{worst_mg:.4f}" if math.isfinite(worst_mg) else "n/a"
        top_axes_str = ", ".join(bottleneck_axes[:3]) if bottleneck_axes else "unspecified"
        shift_str = ""
        if spec_contrast_deltas:
            top_k, top_s = next(iter(spec_contrast_deltas.items()))
            shift_str = (
                f"; largest spec shift `{top_k}` ({top_s['failed_mean']:.4g} vs passed {top_s['passed_mean']:.4g})"
            )
        summary = (
            f"{len(failed_sorted)} failed vs {len(contrast_recs)} passing contrast task(s) in `{niche_key}` "
            f"under `{rec_prob}` (worst_margin={worst_mg_str}; bottleneck_axes={top_axes_str}{shift_str})."
        )
        cid = "fc_" + hashlib.sha256(f"{rec_prob}|{niche_key}".encode("utf-8")).hexdigest()[:10]
        brief = FailureClusterBrief(
            cluster_id=cid,
            recurring_problem=rec_prob,
            niche_key=niche_key,
            failed_task_ids=tuple(r["task_id"] for r in failed_sorted),
            passing_contrast_task_ids=tuple(r["task_id"] for r in contrast_recs),
            common_violations=common_violations,
            bottleneck_axes=bottleneck_axes,
            spec_contrast_deltas=spec_contrast_deltas,
            skill_contrast=skill_contrast,
            summary=summary,
        )
        ranked_briefs.append(((-len(brief.failed_task_ids), worst_mg, cid), brief))

    ranked_briefs.sort(key=lambda item: item[0])
    return [brief for _, brief in ranked_briefs]


def _is_boilerplate_harness_py(src: str) -> bool:
    """Return True if `harness.py` matches the unmodified `derive_subclass_branch` wrapper."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return False
    saw_parent_loader = False
    class_defs: list[ast.ClassDef] = []
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(node, ast.Assign):
            if (
                isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "load_parent_harness_class"
            ):
                saw_parent_loader = True
                continue
            return False
        if isinstance(node, ast.ClassDef):
            class_defs.append(node)
            continue
        return False
    if not saw_parent_loader or len(class_defs) != 1:
        return False
    for item in class_defs[0].body:
        if isinstance(item, ast.Expr) and isinstance(item.value, ast.Constant) and isinstance(item.value.value, str):
            continue
        if isinstance(item, ast.Pass):
            continue
        if isinstance(item, ast.FunctionDef) and item.name == "extra_prompt_guidance":
            body = [
                st
                for st in item.body
                if not (isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str))
            ]
            if not body or all(isinstance(st, ast.Pass) for st in body):
                continue
            if len(body) == 1 and isinstance(body[0], ast.Return) and isinstance(body[0].value, ast.Call):
                call = body[0].value
                if (
                    isinstance(call.func, ast.Attribute)
                    and call.func.attr == "extra_prompt_guidance"
                    and isinstance(call.func.value, ast.Call)
                    and isinstance(call.func.value.func, ast.Name)
                    and call.func.value.func.id == "super"
                ):
                    continue
            return False
        return False
    return True


def _apply_disabled_assets(effective: dict[str, bytes], meta: Mapping[str, Any]) -> None:
    disabled = {str(x).strip().lstrip("./") for x in (meta.get("disabled_assets") or ()) if str(x).strip()}
    for item in disabled:
        if item.startswith(("tools/", "policies/")):
            fname = Path(item).name
            sub = item.split("/", 1)[0]
            effective.pop(f"{sub}/{fname if fname.endswith('.py') else fname + '.py'}", None)
        elif "/" not in item and item.endswith(".py"):
            effective.pop(f"tools/{item}", None)
            effective.pop(f"policies/{item}", None)
        else:
            rem = item[len("skills/"):] if item.startswith("skills/") else item
            sid = (
                Path(rem).parent.name
                if rem.upper().endswith("/SKILL.MD")
                else (Path(rem).stem if rem.lower().endswith(".md") else rem.strip("/"))
            )
            effective.pop(f"skills/{sid}/SKILL.md", None)
            effective.pop(f"skills/{sid}.md", None)


def _branch_chain_dirs(archive: MetronArchive, branch_id: str) -> list[Path]:
    chain: list[Path] = []
    seen: set[str] = set()
    cur: str | None = str(branch_id)
    while cur and cur not in seen:
        seen.add(cur)
        bdir = archive.inner_harnesses_dir / cur
        if not bdir.is_dir():
            break
        chain.append(bdir)
        mp = bdir / "meta.json"
        if not mp.is_file():
            break
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            break
        parent_id = meta.get("parent_id")
        cur = str(parent_id) if parent_id else None
    chain.reverse()
    return chain


def _effective_branch_files(archive: MetronArchive, branch_id: str) -> dict[str, bytes]:
    """Compute effective inherited asset map for `branch_id`, excluding `meta.json` and boilerplate `harness.py`."""
    effective: dict[str, bytes] = {}
    for bdir in _branch_chain_dirs(archive, branch_id):
        is_base = bdir.name == "base_v0"
        snap = _snapshot_tree_bytes(bdir)
        for rel, data in snap.items():
            if rel == "meta.json" or rel.endswith("__init__.py"):
                continue
            if rel == "harness.py":
                if is_base or _is_boilerplate_harness_py(data.decode("utf-8", errors="ignore")):
                    continue
            if rel == "thin_mem.md" and not data.strip():
                effective.pop("thin_mem.md", None)
                continue
            effective[rel] = data
        mp = bdir / "meta.json"
        if mp.is_file():
            try:
                _apply_disabled_assets(effective, json.loads(mp.read_text(encoding="utf-8")))
            except Exception:
                pass
    return effective


def _render_pair_unified_diff(
    parent_a: str,
    parent_b: str,
    files_a: Mapping[str, bytes],
    files_b: Mapping[str, bytes],
    ordered_rels: Sequence[str],
    *,
    max_lines_per_file: int = 45,
    max_total_chars: int = 4200,
) -> str:
    chunks: list[str] = []
    total_chars = 0
    truncated = False
    for rel in ordered_rels:
        ba, bb = files_a.get(rel), files_b.get(rel)
        if ba == bb:
            continue
        try:
            ta = ba.decode("utf-8") if ba is not None else ""
            tb = bb.decode("utf-8") if bb is not None else ""
            diff_lines = list(
                difflib.unified_diff(
                    ta.splitlines(),
                    tb.splitlines(),
                    fromfile=f"{parent_a}/{rel}" if ba is not None else "/dev/null",
                    tofile=f"{parent_b}/{rel}" if bb is not None else "/dev/null",
                    lineterm="",
                )
            )
            if len(diff_lines) > max_lines_per_file:
                diff_lines = [*diff_lines[:max_lines_per_file], f"... ({len(diff_lines) - max_lines_per_file} lines truncated)"]
            block = "\n".join(diff_lines)
        except UnicodeDecodeError:
            block = f"--- {parent_a}/{rel}\n+++ {parent_b}/{rel}\n[binary file differs]"
        if not block:
            continue
        if total_chars + len(block) + 2 > max_total_chars:
            rem = max_total_chars - total_chars
            if rem > 80:
                chunks.append(block[: rem - 32].rstrip() + "\n... (diff excerpt truncated)")
            truncated = True
            break
        chunks.append(block)
        total_chars += len(block) + 2
    out = "\n\n".join(chunks)
    if truncated and not out.endswith("truncated)"):
        out = (out + "\n... (diff excerpt truncated)").strip()
    return out


@dataclass(frozen=True)
class CrossoverPlan:
    """Semantic QD crossover plan pairing two distinct-niche Inner-Harness branches."""

    parent_a: str
    parent_b: str
    niche_a: str
    niche_b: str
    shared_modified_files: tuple[str, ...]
    complementary_files_a: tuple[str, ...]
    complementary_files_b: tuple[str, ...]
    unified_diff_excerpt: str
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "parent_a": self.parent_a,
            "parent_b": self.parent_b,
            "niche_a": self.niche_a,
            "niche_b": self.niche_b,
            "shared_modified_files": list(self.shared_modified_files),
            "complementary_files_a": list(self.complementary_files_a),
            "complementary_files_b": list(self.complementary_files_b),
            "unified_diff_excerpt": self.unified_diff_excerpt,
            "rationale": self.rationale,
        }


def _candidate_branch_fitness(
    entry: Mapping[str, Any],
    lin_score: float | None,
) -> tuple[int, float, float, int]:
    is_trunk = 1 if bool(entry.get("_is_active_trunk", False)) else 0
    mg = _finite_float(entry.get("incubation_min_margin"))
    primary = mg if mg is not None else (lin_score if lin_score is not None else -1e9)
    gain = _finite_float(entry.get("incubation_margin_gain")) or 0.0
    gen = int(entry.get("promoted_at_generation") or entry.get("incubated_at_generation") or 0)
    return (is_trunk, primary, gain, gen)


def select_crossover_parents(
    archive: MetronArchive,
    *,
    domain_id: str,
    aligned_verifier_digest: str,
    active_trunk: str = "base_v0",
    min_niches: int = 2,
) -> CrossoverPlan | None:
    """Select top 2 verifier-aligned branches across distinct MAP-Elites niches for semantic crossover."""
    req_niches = max(2, int(min_niches))
    latest = archive.latest_node_states(kind="inner_harness")
    candidates: dict[str, dict[str, Any]] = {}

    for item in archive.list_incubating_branches(
        domain_cluster=domain_id,
        aligned_verifier_digest=aligned_verifier_digest or None,
    ):
        bid = str(item["branch_id"])
        bdir = archive.inner_harnesses_dir / bid
        if not bdir.is_dir():
            continue
        b_dom = str(item.get("domain_cluster") or domain_id or "*")
        raw_niche = str(item.get("niche_key") or "").strip()
        eff_niche = raw_niche if raw_niche else f"{b_dom}:default:general"
        candidates[bid] = {**item, "branch_id": bid, "eff_niche": eff_niche, "_is_active_trunk": False}

    if active_trunk and active_trunk != "base_v0" and active_trunk not in candidates:
        tdir = archive.inner_harnesses_dir / active_trunk
        mp = tdir / "meta.json"
        if tdir.is_dir() and mp.is_file():
            meta = json.loads(mp.read_text(encoding="utf-8"))
            lin = latest.get(active_trunk)
            status = str(lin.status if lin is not None else meta.get("status", "ACTIVE")).upper()
            b_dig = str(meta.get("aligned_verifier_digest") or "")
            b_dom = str(meta.get("domain_cluster") or "*")
            dig_ok = not aligned_verifier_digest or b_dig == aligned_verifier_digest
            dom_ok = not domain_id or domain_id == "*" or b_dom in ("*", domain_id)
            if status in ("ACTIVE", "INCUBATING") and dig_ok and dom_ok:
                raw_niche = str(meta.get("niche_key") or "").strip()
                eff_niche = raw_niche if raw_niche else f"{b_dom}:trunk:{active_trunk}"
                candidates[active_trunk] = {
                    **meta,
                    "branch_id": active_trunk,
                    "branch_dir": str(tdir),
                    "eff_niche": eff_niche,
                    "_is_active_trunk": True,
                }

    # Keep the single strongest elite per distinct niche cell
    elites_by_niche: dict[str, tuple[tuple[int, float, float, int], dict[str, Any]]] = {}
    for bid, item in candidates.items():
        lin = latest.get(bid)
        fit = _candidate_branch_fitness(item, lin.score if lin is not None else None)
        nk = str(item["eff_niche"])
        prev = elites_by_niche.get(nk)
        if prev is None or fit > prev[0]:
            elites_by_niche[nk] = (fit, item)

    if len(elites_by_niche) < req_niches:
        return None

    elites = sorted(elites_by_niche.values(), key=lambda x: (x[0], x[1]["branch_id"]), reverse=True)
    base_files = _effective_branch_files(archive, "base_v0") if (archive.inner_harnesses_dir / "base_v0").is_dir() else {}
    eff_cache: dict[str, dict[str, bytes]] = {
        str(item["branch_id"]): _effective_branch_files(archive, str(item["branch_id"])) for _, item in elites
    }
    mod_cache: dict[str, set[str]] = {
        bid: {rel for rel in (set(files) | set(base_files)) if files.get(rel) != base_files.get(rel)}
        for bid, files in eff_cache.items()
    }

    best_rank: tuple[Any, ...] | None = None
    best_payload: tuple[str, str, str, str, tuple[str, ...], tuple[str, ...], tuple[str, ...]] | None = None

    for i in range(len(elites)):
        fit_a, item_a = elites[i]
        bid_a, niche_a = str(item_a["branch_id"]), str(item_a["eff_niche"])
        files_a, mod_a = eff_cache[bid_a], mod_cache[bid_a]
        for j in range(i + 1, len(elites)):
            fit_b, item_b = elites[j]
            bid_b, niche_b = str(item_b["branch_id"]), str(item_b["eff_niche"])
            if niche_a == niche_b:
                continue
            files_b, mod_b = eff_cache[bid_b], mod_cache[bid_b]

            shared = tuple(sorted(rel for rel in (mod_a & mod_b) if files_a.get(rel) != files_b.get(rel)))
            comp_a = tuple(sorted(mod_a - mod_b))
            comp_b = tuple(sorted(mod_b - mod_a))

            comp_assets = sum(
                1 for rel in (*comp_a, *comp_b) if rel.startswith(("tools/", "skills/", "policies/"))
            )
            has_shared = bool(shared)
            has_both_comp = bool(comp_a) and bool(comp_b)
            if has_shared and (comp_a or comp_b):
                tier = 3
            elif has_shared or (has_both_comp and comp_assets > 0):
                tier = 2
            elif comp_a or comp_b:
                tier = 1
            else:
                tier = 0

            rank_key = (
                tier,
                len(shared) + comp_assets,
                fit_a[0] + fit_b[0],
                round(fit_a[1] + fit_b[1], 6),
                round(fit_a[2] + fit_b[2], 6),
                fit_a[3] + fit_b[3],
                bid_a,
                bid_b,
            )
            if best_rank is None or rank_key > best_rank:
                best_rank = rank_key
                best_payload = (bid_a, bid_b, niche_a, niche_b, shared, comp_a, comp_b)

    if best_payload is None:
        return None

    bid_a, bid_b, niche_a, niche_b, shared, comp_a, comp_b = best_payload
    ordered_rels = [*shared, *comp_a, *comp_b]
    diff_excerpt = _render_pair_unified_diff(
        bid_a,
        bid_b,
        eff_cache[bid_a],
        eff_cache[bid_b],
        ordered_rels,
    )
    if shared:
        merge_note = (
            f"{len(shared)} shared modified file(s) ({', '.join(shared[:4])}) conflict under naive grafting "
            "and require semantic synthesis"
        )
    else:
        merge_note = "disjoint file edits across distinct niches enable clean semantic unification"
    rationale = (
        f"Selected `{bid_a}` ({niche_a}) x `{bid_b}` ({niche_b}): {merge_note}; "
        f"complementary assets A={len(comp_a)}, B={len(comp_b)}."
    )
    return CrossoverPlan(
        parent_a=bid_a,
        parent_b=bid_b,
        niche_a=niche_a,
        niche_b=niche_b,
        shared_modified_files=shared,
        complementary_files_a=comp_a,
        complementary_files_b=comp_b,
        unified_diff_excerpt=diff_excerpt,
        rationale=rationale,
    )


def _task_score_val(metrics: Mapping[str, Any]) -> float:
    sc = _mfloat(metrics, "composite_score", _mfloat(metrics, "primary_score", 0.0))
    return sc if sc is not None else 0.0


def check_crossover_joint_ratchet(
    parent_a_tasks: Mapping[str, Mapping[str, Any]],
    parent_b_tasks: Mapping[str, Mapping[str, Any]],
    child_tasks: Mapping[str, Mapping[str, Any]],
    *,
    anchor_before: Mapping[str, Mapping[str, Any]] = {},
    anchor_after: Mapping[str, Mapping[str, Any]] = {},
    max_anchor_score_drop: float = 0.02,
) -> RatchetDecision:
    """Joint zero-regression crossover ratchet enforcing `FGT == 0` vs Parent A, Parent B, and anchors + `OOB == 0`."""
    all_parent_ids = sorted(set(parent_a_tasks) | set(parent_b_tasks))
    union_ids = [tid for tid in all_parent_ids if tid in child_tasks]

    violations: list[str] = []

    def _add_v(msg: str) -> None:
        if msg not in violations:
            violations.append(msg)

    fgt_a = 0
    for tid in sorted(parent_a_tasks):
        if bool(parent_a_tasks[tid].get("passed", False)):
            if tid not in child_tasks:
                fgt_a += 1
                _add_v(f"parent_a_forgetting_missing: {tid} passed in parent_a but missing in child")
            elif not bool(child_tasks[tid].get("passed", False)):
                fgt_a += 1
                _add_v(f"parent_a_forgetting_pass: {tid} regressed True->False")

    fgt_b = 0
    for tid in sorted(parent_b_tasks):
        if bool(parent_b_tasks[tid].get("passed", False)):
            if tid not in child_tasks:
                fgt_b += 1
                _add_v(f"parent_b_forgetting_missing: {tid} passed in parent_b but missing in child")
            elif not bool(child_tasks[tid].get("passed", False)):
                fgt_b += 1
                _add_v(f"parent_b_forgetting_pass: {tid} regressed True->False")

    fgt_anchor = 0
    ab = anchor_before or {}
    aa = anchor_after or {}
    for tid in sorted(ab):
        b_ok = bool(ab[tid].get("passed", False))
        if tid not in aa:
            if b_ok:
                fgt_anchor += 1
                _add_v(f"anchor_forgetting_missing: {tid} passed before but missing in anchor_after")
            continue
        for inv_v in _check_paired_counterfactual_invariants(ab[tid], aa[tid]):
            _add_v(f"anchor[{tid}]:{inv_v}")
        a_ok = bool(aa[tid].get("passed", False))
        if b_ok and not a_ok:
            fgt_anchor += 1
            _add_v(f"anchor_forgetting_pass: {tid} regressed True->False")
        elif b_ok and a_ok:
            sb = _mfloat(ab[tid], "composite_score", _mfloat(ab[tid], "primary_score"))
            sa = _mfloat(aa[tid], "composite_score", _mfloat(aa[tid], "primary_score"))
            if sb is not None and sa is not None and (sb - sa) > max_anchor_score_drop + 1e-9:
                fgt_anchor += 1
                _add_v(f"anchor_forgetting_score: {tid} dropped {sb:.4f}->{sa:.4f}")

    # Enforce paired counterfactual invariants & OOB == 0 on every child evaluation
    for tid in sorted(child_tasks):
        cm = child_tasks[tid]
        if tid in parent_a_tasks:
            for inv_v in _check_paired_counterfactual_invariants(parent_a_tasks[tid], cm):
                _add_v(f"task[{tid}]:{inv_v}")
        if tid in parent_b_tasks:
            for inv_v in _check_paired_counterfactual_invariants(parent_b_tasks[tid], cm):
                _add_v(f"task[{tid}]:{inv_v}")
        if tid not in parent_a_tasks and tid not in parent_b_tasks:
            for inv_v in _check_paired_counterfactual_invariants({}, cm):
                _add_v(f"task[{tid}]:{inv_v}")

    fgt_total = fgt_a + fgt_b + fgt_anchor
    if not union_ids:
        details_empty = {
            "fgt_a": fgt_a,
            "fgt_b": fgt_b,
            "fgt_anchor": fgt_anchor,
            "union_passes_a": 0,
            "union_passes_b": 0,
            "union_passes_before_best": 0,
            "union_passes_child": 0,
            "delta_margin": 0.0,
            "delta_score": 0.0,
            "union_task_ids": [],
        }
        _add_v("empty_crossover_union")
        return RatchetDecision(False, "; ".join(violations), fgt_total, False, tuple(violations), details_empty)

    passes_a = sum(1 for tid in union_ids if bool((parent_a_tasks.get(tid) or {}).get("passed", False)))
    passes_b = sum(1 for tid in union_ids if bool((parent_b_tasks.get(tid) or {}).get("passed", False)))
    union_passes_before_best = max(passes_a, passes_b)
    union_passes_child = sum(1 for tid in union_ids if bool(child_tasks[tid].get("passed", False)))

    def _parent_deltas(p_map: Mapping[str, Mapping[str, Any]]) -> tuple[float, float, float, float]:
        shared_ids = [tid for tid in union_ids if tid in p_map]
        p_score = sum(_task_score_val(p_map[tid]) for tid in shared_ids)
        c_score = sum(_task_score_val(child_tasks[tid]) for tid in shared_ids)
        mg_pairs = [
            (pm, cm)
            for tid in shared_ids
            if (pm := _mfloat(p_map[tid], "min_margin")) is not None
            and (cm := _mfloat(child_tasks[tid], "min_margin")) is not None
        ]
        p_mg = sum(pm for pm, _ in mg_pairs)
        c_mg = sum(cm for _, cm in mg_pairs)
        return p_score, c_score - p_score, p_mg, c_mg - p_mg

    score_a, d_score_a, mg_a, d_mg_a = _parent_deltas(parent_a_tasks)
    score_b, d_score_b, mg_b, d_mg_b = _parent_deltas(parent_b_tasks)

    best_is_a = (passes_a, score_a, mg_a) >= (passes_b, score_b, mg_b)
    delta_score_best = d_score_a if best_is_a else d_score_b
    delta_margin_best = d_mg_a if best_is_a else d_mg_b

    strictly_better_pass = union_passes_child > union_passes_before_best
    strictly_better_quality = (
        union_passes_child == union_passes_before_best
        and (delta_score_best > 1e-6 or delta_margin_best > 1e-6)
        and delta_score_best >= -1e-6
    )
    improved = bool(strictly_better_pass or strictly_better_quality)

    details: dict[str, Any] = {
        "fgt_a": fgt_a,
        "fgt_b": fgt_b,
        "fgt_anchor": fgt_anchor,
        "union_passes_a": passes_a,
        "union_passes_b": passes_b,
        "union_passes_before_best": union_passes_before_best,
        "union_passes_child": union_passes_child,
        "delta_margin": round(delta_margin_best, 6),
        "delta_margin_a": round(d_mg_a, 6),
        "delta_margin_b": round(d_mg_b, 6),
        "delta_score": round(delta_score_best, 6),
        "delta_score_a": round(d_score_a, 6),
        "delta_score_b": round(d_score_b, 6),
        "best_parent": "parent_a" if best_is_a else "parent_b",
        "union_task_ids": list(union_ids),
    }

    if violations:
        return RatchetDecision(False, "; ".join(violations), fgt_total, improved, tuple(violations), details)
    if not improved:
        return RatchetDecision(
            False,
            (
                f"no_strict_crossover_union_gain("
                f"passes={union_passes_child} vs best={union_passes_before_best}, "
                f"delta_score={delta_score_best:+.4f}, delta_margin={delta_margin_best:+.4f})"
            ),
            0,
            False,
            (),
            details,
        )
    return RatchetDecision(
        True,
        (
            f"adopted_crossover_joint_ratchet("
            f"passes={union_passes_before_best}->{union_passes_child}, "
            f"delta_margin={delta_margin_best:+.4f}, fgt=0)"
        ),
        0,
        True,
        (),
        details,
    )


def _summarize_parent_branch(archive: MetronArchive, branch_id: str) -> dict[str, Any]:
    bdir = archive.inner_harnesses_dir / branch_id
    mp = bdir / "meta.json"
    meta = json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else {}
    eff = _effective_branch_files(archive, branch_id)
    tools = sorted(rel for rel in eff if rel.startswith("tools/") and rel.endswith(".py"))
    policies = sorted(rel for rel in eff if rel.startswith("policies/") and rel.endswith(".py"))
    skills = sorted(rel for rel in eff if rel.startswith("skills/") and rel.endswith(".md"))
    return {
        "branch_id": branch_id,
        "status": str(meta.get("status") or "UNKNOWN"),
        "domain_cluster": str(meta.get("domain_cluster") or "*"),
        "niche_key": str(meta.get("niche_key") or ""),
        "incubation_min_margin": _finite_float(meta.get("incubation_min_margin")),
        "incubation_margin_gain": _finite_float(meta.get("incubation_margin_gain")),
        "tools": tools,
        "policies": policies,
        "skills": skills,
        "thin_mem_chars": len(eff.get("thin_mem.md", b"").decode("utf-8", errors="ignore")),
        "design_lessons": list(meta.get("design_lessons") or [])[:6],
    }


def stage_crossover_parents(
    archive: MetronArchive,
    plan: CrossoverPlan,
    stage_root: Path,
) -> dict[str, Path]:
    """Stage read-only snapshots of `parent_a/`, `parent_b/`, and `crossover_diff.patch` into `stage_root`."""
    root = Path(stage_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    src_a = (archive.inner_harnesses_dir / plan.parent_a).resolve()
    src_b = (archive.inner_harnesses_dir / plan.parent_b).resolve()
    if not src_a.is_dir():
        raise FileNotFoundError(f"Crossover parent_a directory missing: {src_a}")
    if not src_b.is_dir():
        raise FileNotFoundError(f"Crossover parent_b directory missing: {src_b}")

    dst_a = root / "parent_a"
    dst_b = root / "parent_b"
    patch_path = root / "crossover_diff.patch"
    _copy_branch_clean(src_a, dst_a)
    _copy_branch_clean(src_b, dst_b)
    if patch_path.exists():
        try:
            os.chmod(patch_path, 0o600)
        except OSError:
            pass

    eff_a = _effective_branch_files(archive, plan.parent_a)
    eff_b = _effective_branch_files(archive, plan.parent_b)
    ordered = [*plan.shared_modified_files, *plan.complementary_files_a, *plan.complementary_files_b]
    full_diff = _render_pair_unified_diff(
        plan.parent_a,
        plan.parent_b,
        eff_a,
        eff_b,
        ordered,
        max_lines_per_file=120,
        max_total_chars=24000,
    )
    patch_header = "\n".join([
        f"# Semantic QD Crossover Patch: {plan.parent_a} ({plan.niche_a}) x {plan.parent_b} ({plan.niche_b})",
        f"# Shared modified files (semantic merge required): {list(plan.shared_modified_files)}",
        f"# Complementary files A: {list(plan.complementary_files_a)}",
        f"# Complementary files B: {list(plan.complementary_files_b)}",
        "",
    ])
    patch_body = full_diff or plan.unified_diff_excerpt or "# (no file-level diff)"
    patch_path.write_text(patch_header + patch_body + "\n", encoding="utf-8")

    _chmod_tree_readonly(dst_a)
    _chmod_tree_readonly(dst_b)
    try:
        os.chmod(patch_path, 0o444)
    except OSError:
        pass
    return {
        "parent_a": dst_a,
        "parent_b": dst_b,
        "crossover_diff_patch": patch_path,
    }


def build_crossover_prompt_context(
    archive: MetronArchive,
    plan: CrossoverPlan,
) -> dict[str, Any]:
    """Build structured context and a compact Markdown synthesis directive for `OuterHarnessOptimizer`."""
    sum_a = _summarize_parent_branch(archive, plan.parent_a)
    sum_b = _summarize_parent_branch(archive, plan.parent_b)
    diff_block = plan.unified_diff_excerpt[:2200]
    if len(plan.unified_diff_excerpt) > 2200:
        diff_block = diff_block.rstrip() + "\n... (see crossover_diff.patch for full diff)"

    lines: list[str] = [
        "## Semantic QD Branch Crossover Directive",
        f"- **Parent A**: `{plan.parent_a}` (niche=`{plan.niche_a}`) — tools={sum_a['tools']}, policies={sum_a['policies']}, skills={sum_a['skills']}",
        f"- **Parent B**: `{plan.parent_b}` (niche=`{plan.niche_b}`) — tools={sum_b['tools']}, policies={sum_b['policies']}, skills={sum_b['skills']}",
        f"- **Selection Rationale**: {plan.rationale}",
        "- **Staged Read-Only Inputs**: `parent_a/`, `parent_b/`, and `crossover_diff.patch`. Edit ONLY `candidate/`.",
        "- **Synthesis Requirements**:",
        "  1. Synthesize ONE unified OO-Harness subclass in `candidate/` inheriting the domain strengths of BOTH `parent_a/` and `parent_b/` so all passing tasks from BOTH parents and anchors remain passing (`FGT == 0`).",
        (
            f"  2. **Semantic Merge Conflicts (`shared_modified_files`)**: `{list(plan.shared_modified_files)}` — "
            "do NOT blindly overwrite one parent with the other; reconcile logic/predicates semantically."
            if plan.shared_modified_files
            else "  2. **Disjoint Assets**: Integrate complementary tools, policies, and skills cleanly without redundant duplication."
        ),
        f"  3. **Complementary Assets**: from A=`{list(plan.complementary_files_a)}`; from B=`{list(plan.complementary_files_b)}`.",
        "  4. **SkillPlumber Contract Discipline**: Keep every `candidate/skills/<id>/SKILL.md` strictly `<= 40` non-empty lines with mutually-exclusive `when:` predicates across niches (`<= 1` skill fires per task) and numeric `falsify_if:`.",
        "  5. **VERSE Self-Tests & Bounds**: Every `.py` file in `candidate/tools/` and `candidate/policies/` MUST pass deterministic `< 5s` `self_test()` under isolated `python -I`. Keep `candidate/thin_mem.md <= 1200` chars and `OOB == 0`.",
    ]
    if diff_block.strip():
        lines.extend(["", "### Unified Diff Excerpt (`parent_a` vs `parent_b`)", "```diff", diff_block, "```"])

    prompt_md = "\n".join(lines) + "\n"
    return {
        "mode": "semantic_qd_crossover",
        "plan": plan.to_dict(),
        "parent_a": plan.parent_a,
        "parent_b": plan.parent_b,
        "niche_a": plan.niche_a,
        "niche_b": plan.niche_b,
        "shared_modified_files": list(plan.shared_modified_files),
        "complementary_files_a": list(plan.complementary_files_a),
        "complementary_files_b": list(plan.complementary_files_b),
        "parent_a_summary": sum_a,
        "parent_b_summary": sum_b,
        "constraints": {
            "max_skill_md_lines": 40,
            "max_thin_mem_chars": 1200,
            "require_self_test": True,
            "zero_forgetting_both_parents": True,
        },
        "prompt_markdown": prompt_md,
    }


__all__ = [
    "CrossoverPlan",
    "FailureClusterBrief",
    "build_crossover_prompt_context",
    "check_crossover_joint_ratchet",
    "select_crossover_parents",
    "stage_crossover_parents",
    "synthesize_batch_failure_clusters",
]
