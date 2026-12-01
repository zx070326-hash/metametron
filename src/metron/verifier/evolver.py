"""Signal 1: Human Feedback -> Verifier Evolution (`VerifierEvolver`).

Implements the Distill-Verify-Compile pipeline:
  1. Factorizes sparse `HumanFeedback` (critique / pairwise / verdict) + multi-domain
     physics multi-fidelity residuals into candidate updates across T1, T2, and T3.
  2. Compiles human engineering intuition into deterministic T2 `TastePredicate`
     rules (`Distill-to-Code`, supporting declarative ops + AST-whitelisted pure
     relational `expr` rules), verified via a deterministic sandbox unit-test gate.
  3. Fits per-domain T1 Ridge residual predictors + split/LOO conformal quantiles
     `q_{1-alpha}` + empirical trust-region statistics for safe oracle replacement.
  4. Fits T3 regularized Bradley-Terry weights + diagonal Fisher uncertainties
     powering active sparse human querying.
  5. Enforces the **Verifier Consistency Ratchet**: rejects any candidate V_{t+1}
     that regresses on previously agreed human consensus H_{1:t-1} and reports the
     exact conflicting prior feedback IDs.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
import re
from typing import Any, Callable, Mapping, Sequence

from metron.verifier.executable_taste import (
    ExecutableTasteChecker,
    checker_from_rule_dict,
    verify_executable_taste_checker,
)
from metron.verifier.hybrid import HybridVerifier, verify_predicate_sandbox
from metron.verifier.schema import (
    ALLOWED_PREDICATE_OPS,
    CandidateRecord,
    HumanFeedback,
    PhysicsEnvelopeRule,
    PreferenceWeights,
    TastePredicate,
    VerifierDiffReport,
    VerifierSnapshot,
)


@dataclass(frozen=True)
class VerifierEvolutionResult:
    adopted: bool
    reason: str
    before_snapshot: VerifierSnapshot
    candidate_snapshot: VerifierSnapshot
    active_snapshot: VerifierSnapshot
    prior_consistency_before: float
    prior_consistency_after: float
    new_consistency_before: float
    new_consistency_after: float
    diff_report: VerifierDiffReport
    conflicting_feedback_ids: tuple[str, ...] = ()
    sandbox_rejected_rules: tuple[str, ...] = ()
    quarantined_feedback_ids: tuple[str, ...] = ()


def _extract_feature_value(cand: CandidateRecord, field: str) -> float | None:
    raw: Any = None
    if field in cand.descriptors:
        raw = cand.descriptors[field]
    elif field in cand.metrics:
        raw = cand.metrics[field]
    elif field == "primary_score":
        raw = cand.primary_score
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(float(raw)):
        return float(raw)
    return None


def _parse_deterministic_critique_rules(
    fb: HumanFeedback,
    candidates: Mapping[str, CandidateRecord] = {},
) -> list[dict[str, Any]]:
    """Extract deterministic T2/T1 rule proposals from structured hints or natural-language critique.

    Handles:
      - Explicit `fb.extracted_rules`
      - Direct symbolic inequalities (`num_layers <= 6`, `min_layer_nm >= 15`)
      - Derived ratio/count expressions (`max_layer_nm / min_layer_nm <= 8`, `len(materials_used) <= 3`)
      - Natural-language threshold phrases matched against known candidate descriptor names
        (`"at most 6 layers"`, `"no more than 5 num_layers"`, `"at least 20 min_layer_nm"`)
      - Multi-fidelity discrepancy thresholds (`"discrepancy < 10%"`, `"rcwa"`, `"continuum"`, `"mirage"`)
    """
    rules: list[dict[str, Any]] = [dict(r) for r in fb.extracted_rules]
    if rules:
        return rules

    text_raw = fb.rationale.strip()
    text = text_raw.lower()
    seen_sigs: set[tuple[str, str, str]] = set()

    # 1. Explicit derived ratio expressions: e.g. "max_layer_nm / min_layer_nm <= 8.0"
    ratio_pat = re.compile(
        r"\b([a-z][a-z0-9_]{1,40})\s*/\s*([a-z][a-z0-9_]{1,40})\s*(<=|>=|<|>)\s*(-?\d+(?:\.\d+)?)\b"
    )
    for m in ratio_pat.finditer(text):
        num_f, den_f, op, lim_s = m.group(1), m.group(2), m.group(3), m.group(4)
        lim_v = float(lim_s)
        expr = f"({num_f} / max({den_f}, 1e-9)) {op} {lim_v}"
        margin_expr = (
            f"{lim_v} - ({num_f} / max({den_f}, 1e-9))"
            if op in ("<=", "<")
            else f"({num_f} / max({den_f}, 1e-9)) - {lim_v}"
        )
        pid = f"taste_ratio_{num_f}_{den_f}_{fb.feedback_id}"
        sig = ("t2", pid, expr)
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            rules.append(
                {
                    "tier": "t2",
                    "predicate_id": pid,
                    "field": "__expr__",
                    "op": "expr",
                    "value": expr,
                    "expression": expr,
                    "margin_expr": margin_expr,
                    "description": text_raw,
                    "domain_id": fb.domain_id or "*",
                }
            )

    # 2. Explicit len(...) constraints: e.g. "len(materials_used) <= 3"
    len_pat = re.compile(r"\blen\(\s*([a-z][a-z0-9_]{1,40})\s*\)\s*(<=|>=|<|>|==)\s*(\d+)\b")
    for m in len_pat.finditer(text):
        fname, op, lim_s = m.group(1), m.group(2), m.group(3)
        lim_v = int(lim_s)
        expr = f"len({fname}) {op} {lim_v}"
        margin_expr = f"{lim_v} - len({fname})" if op in ("<=", "<") else f"len({fname}) - {lim_v}"
        pid = f"taste_len_{fname}_{fb.feedback_id}"
        sig = ("t2", pid, expr)
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            rules.append(
                {
                    "tier": "t2",
                    "predicate_id": pid,
                    "field": "__expr__",
                    "op": "expr",
                    "value": expr,
                    "expression": expr,
                    "margin_expr": margin_expr,
                    "description": text_raw,
                    "domain_id": fb.domain_id or "*",
                }
            )

    # 3. Direct symbolic numeric constraints: e.g. "num_layers <= 6", "min_thickness >= 15"
    # Mask out already-matched ratio/len spans to avoid double-matching rhs denominators.
    _op_tags = {"<=": "le", "<": "lt", ">=": "ge", ">": "gt", "==": "eq", "!=": "ne"}
    used_pids: set[str] = {str(r.get("predicate_id", "")) for r in rules}

    def _unique_pid(base: str, op_s: str) -> str:
        if base not in used_pids:
            used_pids.add(base)
            return base
        tagged = f"{base}_{_op_tags.get(op_s, 'op')}"
        idx_u = 2
        cand_id = tagged
        while cand_id in used_pids:
            cand_id = f"{tagged}_{idx_u}"
            idx_u += 1
        used_pids.add(cand_id)
        return cand_id

    masked = ratio_pat.sub(" ", len_pat.sub(" ", text))
    sym_pat = re.compile(r"\b([a-z][a-z0-9_]{1,40})\s*(<=|>=|<|>|==|!=)\s*(-?\d+(?:\.\d+)?)\b")
    for m in sym_pat.finditer(masked):
        fname, op, num_s = m.group(1), m.group(2), m.group(3)
        val: int | float = float(num_s) if "." in num_s else int(num_s)
        pid = _unique_pid(f"taste_{fname}_{fb.feedback_id}", op)
        sig = ("t2", fname, f"{op}{val}")
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            rules.append(
                {
                    "tier": "t2",
                    "predicate_id": pid,
                    "field": fname,
                    "op": op,
                    "value": val,
                    "description": text_raw,
                    "domain_id": fb.domain_id or "*",
                }
            )

    # 4. Natural-language bounds matched against known descriptor names in candidates
    known_fields: set[str] = set()
    for cid in fb.candidate_ids:
        if cid in candidates:
            known_fields.update(str(k) for k in candidates[cid].descriptors.keys())
            known_fields.update(str(k) for k in candidates[cid].metrics.keys())
    if known_fields:
        nl_upper = re.compile(
            r"\b(?:at most|no more than|max(?:imum)?|under|below)\s+(-?\d+(?:\.\d+)?)\s+([a-z][a-z0-9_]{1,40})\b"
        )
        nl_lower = re.compile(
            r"\b(?:at least|min(?:imum)?|above|over)\s+(-?\d+(?:\.\d+)?)\s+([a-z][a-z0-9_]{1,40})\b"
        )
        for pat, op in ((nl_upper, "<="), (nl_lower, ">=")):
            for m in pat.finditer(text):
                num_s, token = m.group(1), m.group(2)
                matched_field = next(
                    (f for f in sorted(known_fields) if f.lower() == token or token in f.lower()),
                    None,
                )
                if matched_field is None:
                    continue
                val_n: int | float = float(num_s) if "." in num_s else int(num_s)
                sig = ("t2", matched_field, f"{op}{val_n}")
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    rules.append(
                        {
                            "tier": "t2",
                            "predicate_id": _unique_pid(f"taste_{matched_field}_{fb.feedback_id}", op),
                            "field": matched_field,
                            "op": op,
                            "value": val_n,
                            "description": text_raw,
                            "domain_id": fb.domain_id or "*",
                        }
                    )

    # 5. Multi-fidelity / physics discrepancy mentions -> T1 envelope rule
    # Pairwise preference rationales without extracted_rules belong to T3, not T1 overwrites!
    if fb.kind != "pairwise" and any(
        k in text
        for k in ("3d", "continuum", "rcwa", "full-wave", "full wave", "f06", "discrepancy", "mirage")
    ):
        pct_match = re.search(r"(\d+(?:\.\d+)?)\s*%", text)
        max_disc = min(0.50, max(0.01, float(pct_match.group(1)) / 100.0)) if pct_match else 0.10
        rules.append(
            {
                "tier": "t1",
                "rule_id": f"env_{fb.domain_id or 'global'}_fidelity",
                "domain_id": fb.domain_id or "*",
                "max_surrogate_discrepancy_rel": max_disc,
                "require_perturbed_feasibility": True,
            }
        )

    return rules


class LLMDistillRuleCompiler:
    """Pluggable LLM-backed Distill-to-Code compiler with strict JSON & AST validation.

    Wraps any `(prompt: str) -> str` callable (OpenAI/Codex/Anthropic/local model)
    and falls back cleanly to `_parse_deterministic_critique_rules` if the LLM output
    is unparseable or violates AST safety.
    """

    def __init__(
        self,
        llm_fn: Callable[[str], str],
        *,
        fallback_deterministic: bool = True,
    ) -> None:
        self.llm_fn = llm_fn
        self.fallback_deterministic = bool(fallback_deterministic)
        self.calls_made: int = 0

    def __call__(
        self,
        fb: HumanFeedback,
        candidates: Mapping[str, CandidateRecord],
    ) -> list[dict[str, Any]]:
        if fb.extracted_rules:
            return [dict(r) for r in fb.extracted_rules]
        cand_summaries = {
            cid: {
                "descriptors": candidates[cid].descriptors,
                "metrics": candidates[cid].metrics,
                "primary_score": candidates[cid].primary_score,
                "oracle_discrepancy_rel": candidates[cid].oracle_discrepancy_rel,
            }
            for cid in fb.candidate_ids
            if cid in candidates
        }
        prompt = (
            "Distill the following scientist feedback into deterministic JSON rules.\n"
            f"FEEDBACK: {json.dumps(fb.to_dict(), ensure_ascii=False)}\n"
            f"CANDIDATES: {json.dumps(cand_summaries, ensure_ascii=False)}\n"
            "Return ONLY a JSON object with key 'rules': a list of dicts with "
            "tier in {'t1','t2','t2_python'}. "
            "For t2: predicate_id, field, op in "
            f"{sorted(ALLOWED_PREDICATE_OPS)}, value (and expression if op=='expr'), description. "
            "For t2_python (complex arrays/2D-geometry/spectra/PDE checks): "
            "checker_id, source_code (standalone Python defining `def check_taste(candidate: dict, report: dict) -> dict` "
            "returning {'passed': bool, 'margin': float|None, 'reason': str}), description.\n"
        )
        self.calls_made += 1
        try:
            raw = self.llm_fn(prompt)
            obj = _extract_json_dict(raw)
            if isinstance(obj, Mapping) and isinstance(obj.get("rules"), list):
                parsed = [dict(r) for r in obj["rules"] if isinstance(r, Mapping)]
                if parsed:
                    return parsed
        except Exception:
            pass
        if self.fallback_deterministic:
            return _parse_deterministic_critique_rules(fb, candidates)
        return []


def _extract_json_dict(text: str) -> dict[str, Any] | None:
    s = (text or "").strip()
    if not s:
        return None
    try:
        d = json.loads(s)
        if isinstance(d, dict):
            return d
    except json.JSONDecodeError:
        pass
    dec = json.JSONDecoder()
    pos = 0
    found: list[dict[str, Any]] = []
    while True:
        idx = s.find("{", pos)
        if idx == -1:
            break
        try:
            obj, end = dec.raw_decode(s, idx)
            if isinstance(obj, dict):
                found.append(obj)
            pos = max(idx + 1, end)
        except json.JSONDecodeError:
            pos = idx + 1
    return found[-1] if found else None


def _score_feedback_consistency(
    snapshot: VerifierSnapshot,
    feedbacks: Sequence[HumanFeedback],
    candidates: Mapping[str, CandidateRecord],
) -> tuple[float, int, tuple[str, ...]]:
    """Compute exact agreement rate of `snapshot` on labeled human feedback items + mismatch IDs."""
    verifier = HybridVerifier(snapshot)
    total = 0
    matched = 0
    mismatched_ids: list[str] = []

    for fb in feedbacks:
        if fb.kind == "pairwise" and len(fb.candidate_ids) >= 2 and fb.preferred_candidate_id:
            cid_a, cid_b = fb.candidate_ids[0], fb.candidate_ids[1]
            if cid_a not in candidates or cid_b not in candidates:
                continue
            total += 1
            pred_pref, _, _ = verifier.compare_pair(candidates[cid_a], candidates[cid_b])
            if pred_pref == fb.preferred_candidate_id:
                matched += 1
            else:
                mismatched_ids.append(fb.feedback_id)
        elif fb.kind in ("verdict", "critique") and fb.human_approved is not None and fb.candidate_ids:
            cid = fb.candidate_ids[0]
            if cid not in candidates:
                continue
            total += 1
            cert = verifier.evaluate(candidates[cid])
            if cert.passed == bool(fb.human_approved):
                matched += 1
            else:
                mismatched_ids.append(fb.feedback_id)

    if total == 0:
        return 1.0, 0, ()
    return matched / float(total), total, tuple(mismatched_ids)


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float] | None:
    """Exact pure-Python Gauss-Jordan solver with partial pivoting for small ridge systems."""
    n = len(b)
    if n == 0:
        return []
    aug = [list(map(float, row)) + [float(rhs)] for row, rhs in zip(a, b)]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) < 1e-12:
            return None
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        piv = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= piv
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if abs(factor) < 1e-15:
                continue
            for j in range(col, n + 1):
                aug[r][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def _conformal_quantile(abs_residuals: Sequence[float], alpha: float) -> float:
    """Finite-sample split-conformal quantile ceil((n + 1)(1 - alpha)) / n."""
    if not abs_residuals:
        return 0.0
    ordered = sorted(max(0.0, float(r)) for r in abs_residuals)
    n = len(ordered)
    a = min(max(float(alpha), 1e-3), 0.5)
    rank = int(math.ceil((n + 1) * (1.0 - a)))
    idx = min(max(rank - 1, 0), n - 1)
    return float(ordered[idx])


def _fit_bt_single_group(
    pairs: Sequence[tuple[CandidateRecord, CandidateRecord]],
    *,
    init_weights: Mapping[str, float] = {},
    init_scales: Mapping[str, float] = {},
    lr: float = 0.25,
    steps: int = 100,
    l2: float = 0.05,
) -> tuple[dict[str, float], dict[str, float], dict[str, float], float]:
    """Fit L2-regularized Bradley-Terry weights for one coherent domain/group."""
    feature_names: set[str] = set(init_weights.keys())
    feature_names.add("primary_score")
    for w_cand, l_cand in pairs:
        for d in (w_cand.descriptors, l_cand.descriptors, w_cand.metrics, l_cand.metrics):
            for k, v in d.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                    feature_names.add(k)

    scales: dict[str, float] = dict(init_scales)
    for fname in sorted(feature_names):
        vals: list[float] = []
        for w_cand, l_cand in pairs:
            for c in (w_cand, l_cand):
                fv = _extract_feature_value(c, fname)
                if fv is not None:
                    vals.append(abs(fv))
        scales[fname] = max(max(vals) if vals else 1.0, 1e-6)

    # Scale L2 adaptively when pair count is small to avoid collinear weight inversion
    eff_l2 = max(float(l2), 0.15 / float(max(len(pairs), 1)))
    weights: dict[str, float] = {
        fname: float(init_weights.get(fname, 1.0 if fname == "primary_score" else 0.0))
        for fname in sorted(feature_names)
    }

    for _ in range(steps):
        grads = {fname: 0.0 for fname in weights}
        for w_cand, l_cand in pairs:
            diff_vec: dict[str, float] = {}
            margin = 0.0
            for fname, w_val in weights.items():
                vw = _extract_feature_value(w_cand, fname)
                vl = _extract_feature_value(l_cand, fname)
                if vw is None or vl is None:
                    continue
                dv = (vw - vl) / scales[fname]
                diff_vec[fname] = dv
                margin += w_val * dv
            clamped = max(-30.0, min(30.0, margin))
            prob = 1.0 / (1.0 + math.exp(-clamped))
            err = 1.0 - prob
            for fname, dv in diff_vec.items():
                grads[fname] += err * dv

        inv_n = 1.0 / float(len(pairs))
        for fname in weights:
            # Mild anchor toward +1.0 on primary_score when regularized
            prior = 0.5 if fname == "primary_score" else 0.0
            weights[fname] += lr * (grads[fname] * inv_n - eff_l2 * (weights[fname] - prior))

    fisher_diag: dict[str, float] = {fname: eff_l2 * float(len(pairs)) for fname in weights}
    total_nll = 0.0
    for w_cand, l_cand in pairs:
        diff_vec = {}
        margin = 0.0
        for fname, w_val in weights.items():
            vw = _extract_feature_value(w_cand, fname)
            vl = _extract_feature_value(l_cand, fname)
            if vw is None or vl is None:
                continue
            dv = (vw - vl) / scales[fname]
            diff_vec[fname] = dv
            margin += w_val * dv
        clamped = max(-30.0, min(30.0, margin))
        prob = 1.0 / (1.0 + math.exp(-clamped))
        total_nll += -math.log(max(prob, 1e-12))
        curv = prob * (1.0 - prob)
        for fname, dv in diff_vec.items():
            fisher_diag[fname] += curv * (dv * dv)

    clean_weights = {
        k: round(v, 5)
        for k, v in sorted(weights.items())
        if abs(v) >= 1e-3 or k == "primary_score"
    }
    clean_scales = {k: round(scales[k], 6) for k in clean_weights}
    uncertainties = {
        k: round(min(4.0, 1.0 / max(fisher_diag.get(k, eff_l2), 1e-4)), 5) for k in clean_weights
    }
    return clean_weights, clean_scales, uncertainties, (total_nll / float(len(pairs)))


def _fit_bradley_terry_weights(
    base_pref: PreferenceWeights,
    pairwise_feedbacks: Sequence[HumanFeedback],
    candidates: Mapping[str, CandidateRecord],
    *,
    hard_gate_verifier: HybridVerifier | None = None,
    lr: float = 0.25,
    steps: int = 100,
    l2: float = 0.05,
) -> PreferenceWeights:
    """Fit domain-isolated L2-regularized Bradley-Terry weights + Fisher uncertainties.

    Aligns strictly with Contract §2.1: when both-admitted (T1+T2 clean) pairs exist for
    a domain, fit T3 continuous trade-off weights exclusively on those clean pairs so
    hard-gate-rejected mirages never invert performance metric weights!
    """
    pairs_by_domain: dict[str, list[tuple[CandidateRecord, CandidateRecord]]] = {}
    all_pairs: list[tuple[CandidateRecord, CandidateRecord]] = []
    for fb in pairwise_feedbacks:
        if fb.kind != "pairwise" or len(fb.candidate_ids) < 2 or not fb.preferred_candidate_id:
            continue
        c0, c1 = fb.candidate_ids[0], fb.candidate_ids[1]
        if c0 not in candidates or c1 not in candidates:
            continue
        if fb.preferred_candidate_id == c0:
            pair = (candidates[c0], candidates[c1])
        elif fb.preferred_candidate_id == c1:
            pair = (candidates[c1], candidates[c0])
        else:
            continue
        dom = pair[0].domain_id or fb.domain_id or "*"
        pairs_by_domain.setdefault(dom, []).append(pair)
        all_pairs.append(pair)

    if not all_pairs:
        return base_pref

    def _select_clean_pairs(
        dom_pairs: Sequence[tuple[CandidateRecord, CandidateRecord]]
    ) -> list[tuple[CandidateRecord, CandidateRecord]]:
        if hard_gate_verifier is None:
            return list(dom_pairs)
        clean = [
            (w, l)
            for w, l in dom_pairs
            if hard_gate_verifier.evaluate(w).verdict in ("ADMITTED", "REJECTED_T3_PREF")
            and hard_gate_verifier.evaluate(l).verdict in ("ADMITTED", "REJECTED_T3_PREF")
        ]
        return clean if clean else list(dom_pairs)

    dom_w: dict[str, dict[str, float]] = dict(base_pref.domain_feature_weights)
    dom_s: dict[str, dict[str, float]] = dict(base_pref.domain_feature_scales)
    dom_u: dict[str, dict[str, float]] = dict(base_pref.domain_feature_uncertainties)
    nll_vals: list[float] = []
    selected_global_pairs: list[tuple[CandidateRecord, CandidateRecord]] = []

    for dom, d_pairs in sorted(pairs_by_domain.items()):
        fit_pairs = _select_clean_pairs(d_pairs)
        selected_global_pairs.extend(fit_pairs)
        cw, cs, cu, nll = _fit_bt_single_group(
            fit_pairs,
            init_weights=base_pref.domain_feature_weights.get(dom, {}),
            init_scales=base_pref.domain_feature_scales.get(dom, {}),
            lr=lr,
            steps=steps,
            l2=l2,
        )
        dom_w[dom] = cw
        dom_s[dom] = cs
        dom_u[dom] = cu
        nll_vals.append(nll)

    # Also maintain backward-compatible global `feature_weights` summary
    if len(pairs_by_domain) == 1:
        only_dom = next(iter(pairs_by_domain))
        clean_weights = dict(dom_w[only_dom])
        clean_scales = dict(dom_s[only_dom])
        uncertainties = dict(dom_u[only_dom])
        mean_nll = nll_vals[0]
    else:
        clean_weights, clean_scales, uncertainties, mean_nll = _fit_bt_single_group(
            selected_global_pairs or all_pairs,
            init_weights=base_pref.feature_weights,
            init_scales=base_pref.feature_scales,
            lr=lr,
            steps=steps,
            l2=l2,
        )

    return PreferenceWeights(
        feature_weights=clean_weights,
        feature_scales=clean_scales,
        bias=base_pref.bias,
        min_preference_threshold=base_pref.min_preference_threshold,
        trained_pair_count=len(all_pairs),
        temperature=base_pref.temperature,
        calibration_log_loss=round(mean_nll, 5),
        feature_uncertainties=uncertainties,
        domain_feature_weights=dom_w,
        domain_feature_scales=dom_s,
        domain_feature_uncertainties=dom_u,
    )


def _fit_t1_residual_model(
    base_rule: PhysicsEnvelopeRule,
    residual_samples: Sequence[Mapping[str, Any]],
    *,
    ridge_l2: float = 1e-2,
    fit_trust_ellipsoid: bool = False,
) -> PhysicsEnvelopeRule:
    """Fit exact standardized Ridge residual predictor + conformal quantile q_{1-alpha}."""
    if not residual_samples:
        return base_rule

    # Accept both `{"features": {...}, "rel_discrepancy": ...}` and Zone-C `ResidualPoint` dicts
    norm_samples: list[tuple[dict[str, float], float]] = []
    for s in residual_samples:
        raw_feats = s.get("features") if isinstance(s.get("features"), Mapping) else s.get("descriptors")
        if not isinstance(raw_feats, Mapping):
            continue
        raw_y = s.get("rel_discrepancy", s.get("primary_rel_diff"))
        if raw_y is None or isinstance(raw_y, bool):
            continue
        yv = abs(float(raw_y))
        if not math.isfinite(yv):
            continue
        clean_f = {
            str(k): float(v)
            for k, v in raw_feats.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
        }
        if clean_f:
            norm_samples.append((clean_f, yv))

    if not norm_samples:
        return base_rule

    # Mondrian / localized trust-region calibration:
    # Out-of-envelope samples are already deterministically escalated by CORE_F04 bounds
    # (or fitted ellipsoidal trust region when enabled), so fit the residual predictor and
    # one-sided upper-bound conformal quantile on in-envelope support!
    all_feat_keys = sorted(
        k for k in norm_samples[0][0].keys() if all(k in feats for feats, _ in norm_samples)
    )
    if not all_feat_keys:
        return base_rule

    feat_means = dict(base_rule.feature_means)
    feat_stds = dict(base_rule.feature_stds)
    max_z = float(base_rule.max_z_radius)
    if fit_trust_ellipsoid:
        in_env_feats = [
            feats for feats, y in norm_samples if y <= float(base_rule.max_surrogate_discrepancy_rel)
        ]
        if len(in_env_feats) >= 3:
            for k in all_feat_keys:
                vals = [f[k] for f in in_env_feats]
                mu = sum(vals) / float(len(vals))
                var = sum((v - mu) ** 2 for v in vals) / float(len(vals))
                feat_means[k] = round(mu, 6)
                feat_stds[k] = round(max(math.sqrt(var), 1e-4), 6)
            if max_z <= 0.0:
                max_z = 2.5

    def _is_in_trust_region(feats: Mapping[str, float]) -> bool:
        for bk, (lo, hi) in base_rule.feature_bounds.items():
            if bk in feats and (feats[bk] < float(lo) or feats[bk] > float(hi)):
                return False
        if (not base_rule.feature_bounds) and max_z > 0.0 and feat_means:
            sq = [
                ((feats[k] - feat_means[k]) / feat_stds[k]) ** 2
                for k in feat_means
                if k in feats and feat_stds.get(k, 0.0) > 1e-12
            ]
            if sq and math.sqrt(sum(sq) / float(len(sq))) > max_z:
                return False
        return True

    in_env_samples = [(f, y) for f, y in norm_samples if _is_in_trust_region(f)]
    fit_samples = in_env_samples if len(in_env_samples) >= 3 else norm_samples

    feat_keys = sorted(
        k for k in fit_samples[0][0].keys() if all(k in feats for feats, _ in fit_samples)
    )
    if not feat_keys:
        return base_rule

    n = len(fit_samples)
    d = len(feat_keys)
    scales = {
        k: max(max(abs(feats[k]) for feats, _ in fit_samples), 1e-6)
        for k in feat_keys
    }

    # Design matrix rows: [1.0, x_1/s_1, ..., x_d/s_d]
    rows: list[list[float]] = [
        [1.0, *(feats[k] / scales[k] for k in feat_keys)] for feats, _ in fit_samples
    ]
    ys = [y for _, y in fit_samples]
    # Adaptive ridge regularization prevents small-sample (d >= n) variance explosion
    eff_l2 = max(float(ridge_l2), 0.25 * float(d) / float(max(n, 1)))

    p = d + 1
    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    for row, y in zip(rows, ys):
        for i in range(p):
            xty[i] += row[i] * y
            for j in range(p):
                xtx[i][j] += row[i] * row[j]
    for i in range(1, p):
        xtx[i][i] += eff_l2

    beta = _solve_linear_system(xtx, xty)
    if beta is None:
        bias = sum(ys) / float(n)
        scaled_w = [0.0] * d
    else:
        bias = beta[0]
        scaled_w = beta[1:]

    # One-sided upper-bound conformal non-conformity score: max(0, y - r_hat(x))
    # Guarantees P(Y <= r_hat(X) + q_{1-alpha}) >= 1 - alpha without double-penalizing over-prediction!
    upper_errs: list[float] = []
    if n >= 4:
        for hold_idx in range(n):
            sub_xtx = [[0.0] * p for _ in range(p)]
            sub_xty = [0.0] * p
            for idx in range(n):
                if idx == hold_idx:
                    continue
                row, y = rows[idx], ys[idx]
                for i in range(p):
                    sub_xty[i] += row[i] * y
                    for j in range(p):
                        sub_xtx[i][j] += row[i] * row[j]
            for i in range(1, p):
                sub_xtx[i][i] += eff_l2
            sub_beta = _solve_linear_system(sub_xtx, sub_xty)
            if sub_beta is not None:
                pred_h = sum(sub_beta[j] * rows[hold_idx][j] for j in range(p))
            else:
                pred_h = bias + sum(scaled_w[j] * rows[hold_idx][j + 1] for j in range(d))
            upper_errs.append(max(0.0, ys[hold_idx] - max(0.0, pred_h)))
    else:
        for row, y in zip(rows, ys):
            pred = bias + sum(scaled_w[j] * row[j + 1] for j in range(d))
            upper_errs.append(max(0.0, y - max(0.0, pred)))

    conf_q = _conformal_quantile(upper_errs, base_rule.conformal_alpha)
    unscaled_w = {
        k: round(scaled_w[idx] / scales[k], 6)
        for idx, k in enumerate(feat_keys)
        if abs(scaled_w[idx]) >= 1e-4
    }

    return replace(
        base_rule,
        residual_bias=round(bias, 6),
        residual_weights=unscaled_w,
        conformal_quantile=round(conf_q, 6),
        calibration_sample_count=n,
        feature_means=feat_means,
        feature_stds=feat_stds,
        max_z_radius=max_z,
    )


def diff_verifiers(before: VerifierSnapshot, after: VerifierSnapshot) -> VerifierDiffReport:
    """Emit a white-box structural diff between Verifier V_before and V_after."""
    b_t1 = {r.rule_id: r for r in before.t1_envelopes}
    a_t1 = {r.rule_id: r for r in after.t1_envelopes}
    added_t1 = tuple(sorted(k for k in a_t1 if k not in b_t1))
    updated_t1 = tuple(sorted(k for k in a_t1 if k in b_t1 and a_t1[k] != b_t1[k]))

    b_t2 = {p.predicate_id: p for p in before.t2_predicates}
    a_t2 = {p.predicate_id: p for p in after.t2_predicates}
    added_t2 = tuple(sorted(k for k in a_t2 if k not in b_t2))
    tightened_t2 = tuple(sorted(k for k in a_t2 if k in b_t2 and a_t2[k] != b_t2[k]))

    b_chk = {c.checker_id: c for c in before.t2_executable_checkers}
    a_chk = {c.checker_id: c for c in after.t2_executable_checkers}
    added_chk = tuple(sorted(k for k in a_chk if k not in b_chk))
    updated_chk = tuple(sorted(k for k in a_chk if k in b_chk and a_chk[k].code_digest != b_chk[k].code_digest))

    all_w_keys = sorted(
        set(before.t3_preference.feature_weights.keys())
        | set(after.t3_preference.feature_weights.keys())
    )
    w_deltas: dict[str, float] = {}
    for k in all_w_keys:
        delta = round(
            float(after.t3_preference.feature_weights.get(k, 0.0))
            - float(before.t3_preference.feature_weights.get(k, 0.0)),
            5,
        )
        if abs(delta) > 1e-6:
            w_deltas[k] = delta

    before_fb = set(before.distilled_feedback_ids)
    new_fb = tuple(fid for fid in after.distilled_feedback_ids if fid not in before_fb)

    return VerifierDiffReport(
        before_version=before.version_id,
        after_version=after.version_id,
        before_digest=before.digest,
        after_digest=after.digest,
        added_t1_rules=added_t1,
        updated_t1_rules=updated_t1,
        added_t2_predicates=added_t2,
        tightened_t2_predicates=tightened_t2,
        t3_weight_deltas=w_deltas,
        newly_absorbed_feedback_ids=new_fb,
        added_t2_checkers=added_chk,
        updated_t2_checkers=updated_chk,
    )


class VerifierEvolver:
    """Evolves `VerifierSnapshot` V_t -> V_{t+1} from sparse Human Feedback + physics residuals.

    Enforces:
      - Strict separation from held-out eval feedback (`is_held_out_eval=True` is NEVER used!).
      - Deterministic Distill-to-Code compilation into T2 `TastePredicate`s (declarative & `expr`)
        with AST-safe sandbox unit-test verification BEFORE ratchet evaluation.
      - Per-domain T1 Ridge + conformal residual envelope calibration.
      - **Verifier Consistency Ratchet**: zero regression on previously aligned human consensus.
    """

    def __init__(
        self,
        *,
        rule_compiler: Callable[[HumanFeedback, Mapping[str, CandidateRecord]], Sequence[dict[str, Any]]] | None = None,
        max_prior_regression: float = 0.0,
        fit_trust_ellipsoid: bool = False,
        isolate_conflicting_feedback: bool = False,
    ) -> None:
        self._rule_compiler = rule_compiler
        self.max_prior_regression = float(max_prior_regression)
        self.fit_trust_ellipsoid = bool(fit_trust_ellipsoid)
        self.isolate_conflicting_feedback = bool(isolate_conflicting_feedback)

    def evolve(
        self,
        current: VerifierSnapshot,
        *,
        new_feedback: Sequence[HumanFeedback],
        prior_feedback: Sequence[HumanFeedback] = (),
        candidates: Mapping[str, CandidateRecord] = {},
        physics_residuals: Sequence[Mapping[str, Any]] = (),
    ) -> VerifierEvolutionResult:
        """Compile new human feedback + physics residuals into V_{t+1} under Consistency Ratchet."""
        res = self._evolve_atomic(
            current,
            new_feedback=new_feedback,
            prior_feedback=prior_feedback,
            candidates=candidates,
            physics_residuals=physics_residuals,
        )
        if (
            res.adopted
            or not self.isolate_conflicting_feedback
            or len([fb for fb in new_feedback if not fb.is_held_out_eval]) <= 1
        ):
            return res

        # Selective conflict isolation: test each non-held-out feedback item against prior consensus
        # and adopt the maximal non-conflicting subset while quarantining offending items.
        train_new = [fb for fb in new_feedback if not fb.is_held_out_eval]
        accepted_subset: list[HumanFeedback] = []
        quarantined: list[str] = []
        conflicting_prior: list[str] = list(res.conflicting_feedback_ids)
        cur_snap = current
        for fb in train_new:
            probe = self._evolve_atomic(
                cur_snap,
                new_feedback=[fb],
                prior_feedback=tuple(prior_feedback) + tuple(accepted_subset),
                candidates=candidates,
                physics_residuals=(),
            )
            if probe.adopted or probe.reason == "no_structural_verifier_change":
                accepted_subset.append(fb)
                if probe.adopted:
                    cur_snap = probe.active_snapshot
            else:
                quarantined.append(fb.feedback_id)
                for cid in probe.conflicting_feedback_ids:
                    if cid not in conflicting_prior:
                        conflicting_prior.append(cid)

        if not accepted_subset and not physics_residuals:
            return replace(
                res,
                quarantined_feedback_ids=tuple(quarantined),
                conflicting_feedback_ids=tuple(conflicting_prior),
            )

        clean_res = self._evolve_atomic(
            current,
            new_feedback=accepted_subset,
            prior_feedback=prior_feedback,
            candidates=candidates,
            physics_residuals=physics_residuals,
        )
        return replace(
            clean_res,
            reason=(
                f"{clean_res.reason}_with_conflict_isolation(quarantined={quarantined})"
                if quarantined
                else clean_res.reason
            ),
            conflicting_feedback_ids=tuple(conflicting_prior),
            quarantined_feedback_ids=tuple(quarantined),
        )

    def _evolve_atomic(
        self,
        current: VerifierSnapshot,
        *,
        new_feedback: Sequence[HumanFeedback],
        prior_feedback: Sequence[HumanFeedback] = (),
        candidates: Mapping[str, CandidateRecord] = {},
        physics_residuals: Sequence[Mapping[str, Any]] = (),
    ) -> VerifierEvolutionResult:
        """Atomic compilation of a feedback batch under the Verifier Consistency Ratchet."""
        # Anti-leakage guard: strictly strip any held-out evaluation feedback
        train_new = [fb for fb in new_feedback if not fb.is_held_out_eval]
        train_prior = [fb for fb in prior_feedback if not fb.is_held_out_eval]

        t1_map: dict[str, PhysicsEnvelopeRule] = {r.rule_id: r for r in current.t1_envelopes}
        t2_map: dict[str, TastePredicate] = {p.predicate_id: p for p in current.t2_predicates}
        t2_checkers_map: dict[str, ExecutableTasteChecker] = {
            c.checker_id: c for c in current.t2_executable_checkers
        }
        distilled_ids: list[str] = list(current.distilled_feedback_ids)
        sandbox_rejected: list[str] = []
        probe_cands = list(candidates.values())[:12]

        for fb in train_new:
            if fb.feedback_id not in distilled_ids:
                distilled_ids.append(fb.feedback_id)

            compiled_rules = (
                list(self._rule_compiler(fb, candidates))
                if self._rule_compiler is not None
                else _parse_deterministic_critique_rules(fb, candidates)
            )
            for rule in compiled_rules:
                tier = str(rule.get("tier", "t2")).strip().lower()
                is_py_checker = tier in ("t2_python", "t2_exec") or (
                    tier == "t2"
                    and (
                        str(rule.get("op", "")).strip() == "python_checker"
                        or bool(str(rule.get("source_code", "")).strip())
                    )
                )
                if is_py_checker:
                    cid_chk = str(
                        rule.get("checker_id") or rule.get("predicate_id") or f"taste_py_{fb.feedback_id}"
                    ).strip()
                    prev_chk = t2_checkers_map.get(cid_chk)
                    src_ids = tuple(
                        dict.fromkeys(
                            (*(prev_chk.source_feedback_ids if prev_chk else ()), fb.feedback_id)
                        )
                    )
                    try:
                        checker = checker_from_rule_dict(
                            {**rule, "checker_id": cid_chk, "description": str(rule.get("description") or fb.rationale)},
                            default_domain=fb.domain_id or "*",
                            source_feedback_ids=src_ids,
                        )
                    except ValueError as exc:
                        sandbox_rejected.append(f"{cid_chk}: {exc}")
                        continue
                    ok_chk, chk_errs = verify_executable_taste_checker(checker, probe_cands)
                    if not ok_chk:
                        sandbox_rejected.append(f"{cid_chk}: {'; '.join(chk_errs)}")
                        continue
                    t2_checkers_map[cid_chk] = checker
                elif tier == "t2":
                    op = str(rule.get("op", "")).strip()
                    field_name = str(rule.get("field", "__expr__" if op == "expr" else "")).strip()
                    if op not in ALLOWED_PREDICATE_OPS or (op != "expr" and not field_name):
                        continue
                    pid = str(rule.get("predicate_id") or f"taste_{field_name}_{op}").strip()
                    existing = t2_map.get(pid)
                    src_ids = tuple(
                        dict.fromkeys(
                            (*(existing.source_feedback_ids if existing else ()), fb.feedback_id)
                        )
                    )
                    try:
                        pred = TastePredicate(
                            predicate_id=pid,
                            field=field_name,
                            op=op,
                            value=rule.get("value", rule.get("expression", "")),
                            description=str(rule.get("description") or fb.rationale),
                            source_feedback_ids=src_ids,
                            domain_id=str(rule.get("domain_id") or fb.domain_id or "*"),
                            severity=str(rule.get("severity", "hard_reject")),  # type: ignore[arg-type]
                            penalty_weight=float(rule.get("penalty_weight", 0.25)),
                            expression=str(rule.get("expression", "")),
                            margin_expr=str(rule.get("margin_expr", "")),
                        )
                    except ValueError as exc:
                        sandbox_rejected.append(f"{pid}: {exc}")
                        continue

                    ok_sb, sb_errs = verify_predicate_sandbox(pred, probe_cands)
                    if not ok_sb:
                        sandbox_rejected.append(f"{pid}: {'; '.join(sb_errs)}")
                        continue
                    t2_map[pid] = pred
                elif tier == "t1":
                    rid = str(rule.get("rule_id") or f"env_{fb.domain_id or 'global'}").strip()
                    prev = t1_map.get(rid)
                    merged_bounds = dict(prev.feature_bounds) if prev else {}
                    for bk, bv in (rule.get("feature_bounds") or {}).items():
                        if isinstance(bv, (list, tuple)) and len(bv) == 2:
                            merged_bounds[str(bk)] = (float(bv[0]), float(bv[1]))
                    src_ids = tuple(
                        dict.fromkeys((*(prev.source_feedback_ids if prev else ()), fb.feedback_id))
                    )
                    t1_map[rid] = PhysicsEnvelopeRule(
                        rule_id=rid,
                        domain_id=str(rule.get("domain_id") or fb.domain_id or "*"),
                        max_surrogate_discrepancy_rel=float(
                            rule.get(
                                "max_surrogate_discrepancy_rel",
                                prev.max_surrogate_discrepancy_rel if prev else 0.15,
                            )
                        ),
                        require_perturbed_feasibility=bool(
                            rule.get(
                                "require_perturbed_feasibility",
                                prev.require_perturbed_feasibility if prev else True,
                            )
                        ),
                        feature_bounds=merged_bounds,
                        residual_bias=prev.residual_bias if prev else 0.0,
                        residual_weights=dict(prev.residual_weights) if prev else {},
                        source_feedback_ids=src_ids,
                        conformal_quantile=prev.conformal_quantile if prev else 0.0,
                        conformal_alpha=float(
                            rule.get("conformal_alpha", prev.conformal_alpha if prev else 0.10)
                        ),
                        calibration_sample_count=prev.calibration_sample_count if prev else 0,
                        feature_means=dict(prev.feature_means) if prev else {},
                        feature_stds=dict(prev.feature_stds) if prev else {},
                        max_z_radius=float(
                            rule.get("max_z_radius", prev.max_z_radius if prev else 0.0)
                        ),
                    )

        # Group multi-fidelity residuals by domain_id so multi-domain streams stay strictly isolated
        if physics_residuals:
            by_domain: dict[str, list[Mapping[str, Any]]] = {}
            for sample in physics_residuals:
                dom = str(sample.get("domain_id") or "*")
                by_domain.setdefault(dom, []).append(sample)
            for dom, dom_samples in sorted(by_domain.items()):
                matching_rids = [rid for rid, rule in sorted(t1_map.items()) if rule.domain_id == dom]
                if not matching_rids:
                    rid = f"env_{dom}_fidelity"
                    t1_map[rid] = PhysicsEnvelopeRule(rule_id=rid, domain_id=dom)
                    matching_rids = [rid]
                for rid in matching_rids:
                    t1_map[rid] = _fit_t1_residual_model(
                        t1_map[rid],
                        dom_samples,
                        fit_trust_ellipsoid=self.fit_trust_ellipsoid,
                    )

        # Build interim T1+T2 verifier so T3 Bradley-Terry prioritizes clean post-hard-gate pairs
        sorted_checkers = tuple(t2_checkers_map[k] for k in sorted(t2_checkers_map))
        interim_t12 = VerifierSnapshot(
            version_id=f"V{current.generation + 1}_t12",
            generation=current.generation + 1,
            parent_version_id=current.version_id,
            t1_envelopes=tuple(t1_map[k] for k in sorted(t1_map)),
            t2_predicates=tuple(t2_map[k] for k in sorted(t2_map)),
            t3_preference=current.t3_preference,
            distilled_feedback_ids=tuple(distilled_ids),
            t2_executable_checkers=sorted_checkers,
        )
        all_pairs = [fb for fb in (*train_prior, *train_new) if fb.kind == "pairwise"]
        new_t3 = _fit_bradley_terry_weights(
            current.t3_preference,
            all_pairs,
            candidates,
            hard_gate_verifier=HybridVerifier(interim_t12),
        )

        next_gen = current.generation + 1
        candidate_snap = VerifierSnapshot(
            version_id=f"V{next_gen}",
            generation=next_gen,
            parent_version_id=current.version_id,
            t1_envelopes=tuple(t1_map[k] for k in sorted(t1_map)),
            t2_predicates=tuple(t2_map[k] for k in sorted(t2_map)),
            t3_preference=new_t3,
            distilled_feedback_ids=tuple(distilled_ids),
            t2_executable_checkers=sorted_checkers,
        )

        prior_before, prior_n, prior_mis_before = _score_feedback_consistency(
            current, train_prior, candidates
        )
        prior_after, _, prior_mis_after = _score_feedback_consistency(
            candidate_snap, train_prior, candidates
        )
        new_before, new_n, _ = _score_feedback_consistency(current, train_new, candidates)
        new_after, _, _ = _score_feedback_consistency(candidate_snap, train_new, candidates)
        newly_broken_prior = tuple(
            fid for fid in prior_mis_after if fid not in set(prior_mis_before)
        )

        # Consistency Ratchet decision
        changed = candidate_snap.digest != current.digest
        prior_regressed = prior_n > 0 and (prior_before - prior_after) > self.max_prior_regression + 1e-9
        new_improved_or_maintained = (new_n == 0) or (new_after >= new_before - 1e-9)
        new_strictly_better = (new_n > 0) and (new_after > new_before + 1e-9)

        if not changed:
            adopted = False
            reason = "no_structural_verifier_change"
        elif prior_regressed:
            adopted = False
            reason = (
                f"consistency_ratchet_rejected_prior_regression "
                f"({prior_before:.3f} -> {prior_after:.3f}; broken={list(newly_broken_prior)})"
            )
        elif not new_improved_or_maintained:
            adopted = False
            reason = (
                f"consistency_ratchet_rejected_new_feedback_drop "
                f"({new_before:.3f} -> {new_after:.3f})"
            )
        elif new_strictly_better or bool(physics_residuals) or (new_n == 0 and changed):
            adopted = True
            reason = "adopted_verified_evolution"
        elif new_after >= 1.0 - 1e-9:
            adopted = True
            reason = "adopted_structural_rule_compilation"
        else:
            adopted = False
            reason = (
                f"consistency_ratchet_rejected_no_improvement "
                f"({new_before:.3f} -> {new_after:.3f})"
            )

        active_snap = replace(candidate_snap, consistency_score=round(new_after, 4)) if adopted else current
        diff_rep = diff_verifiers(current, active_snap)
        return VerifierEvolutionResult(
            adopted=adopted,
            reason=reason,
            before_snapshot=current,
            candidate_snapshot=candidate_snap,
            active_snapshot=active_snap,
            prior_consistency_before=round(prior_before, 4),
            prior_consistency_after=round(prior_after, 4),
            new_consistency_before=round(new_before, 4),
            new_consistency_after=round(new_after, 4),
            diff_report=diff_rep,
            conflicting_feedback_ids=newly_broken_prior if prior_regressed else (),
            sandbox_rejected_rules=tuple(sandbox_rejected),
        )
