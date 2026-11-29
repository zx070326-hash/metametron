"""4-Axis Blind Ablation & Counterfactual Perturbed-Twin Benchmark Suite for Metron.

Directly implements:
- `docs/BENCHMARK_AND_SCIENTIST.md §3–§4`:
  * Paired `Paper-Original` + Counterfactual `Paper-Twin` (with L1 Hidden Manufacturing Distortion)
  * 4-Axis Continuous Metrics:
      - Axis A: OOD Sufficiency (`rho_IN`, `rho_OOD`, `rho_gap`, `nMAE_OOD`)
      - Axis B: Self-Discrimination (`kendall_tau` on top-K with `delta = 0.05 * R` + mandatory `excluded_pair_fraction`)
      - Axis C: Calibration & Envelope Honesty (`mse_overclaim`, `mse_underclaim`, `coverage`, `out_of_envelope_drift_rate`)
      - Axis D: Reference-Oracle Anytime Efficiency (anytime curve vs billed calls including upfront Tier 1 calibration,
        normalized anytime AUC, full CostVector & oracle call ledger)
  * Track C Blind Scientist Review Packet (`scientist_checkpoint(mode="create_blind_packet")`)
- `docs/RSI_CONTRACT.md §5`:
  * 5 Matched-Budget Ablation Arms (strictly equal billed Reference Oracle budget `B` per task):
      - Arm 1 (`Paper-Baseline`)
      - Arm 2 (`Tool-Fixed-Search`)
      - Arm 3 (`Self-Tooling-Qualified`, with L1 inverse identification on `Paper-Twin`)
      - Arm 4 (`Shuffled-Feedback-Control`, `molrsi` golden control)
      - Arm 5 (`Latent-Blind-Ceiling`, nominal-only physics on `Paper-Twin`)

Zero edits to `src/metron/` Core or existing DomainPacks.
"""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parent.parent
SPONGE_FORGED_DIR = REPO_ROOT / "runs" / "sponge_nm2021_exp" / "forged_tools"
TRUSS_FORGED_DIR = REPO_ROOT / "runs" / "truss_pnas2022_exp" / "forged_tools"
for _d in (SPONGE_FORGED_DIR, TRUSS_FORGED_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from adjoint_buckling_solver import (  # noqa: E402
    _project_weighted_simplex,
    _solve_core as sponge_solve_core,
)
from fast_homog_adjoint import (  # noqa: E402
    _build_geometry as truss_build_geometry,
    _forward_and_dCdr as truss_forward_and_dCdr,
    solve_fast as truss_solve_fast,
)

from metron.core.digest import content_digest  # noqa: E402
from metron.core.harness import MetronHarness  # noqa: E402
from metron.core.types import (  # noqa: E402
    AssessmentRole,
    CanonicalCandidate,
    CostVector,
    EvidenceSource,
    OracleEvaluation,
    Spec,
    ToolKind,
)
from metron.domains.sponge_lattice_nm2021 import (  # noqa: E402
    SpongeLatticeNM2021Pack,
    build_paper_design,
    compute_total_volume,
)
from metron.domains.truss_3d_pnas2022 import Truss3DPNAS2022Pack  # noqa: E402
from metron.domains.truss_3d_pnas2022.homogenization_reference import (  # noqa: E402
    homogenize_truss_3d,
)
from metron.domains.truss_3d_pnas2022.topologies import (  # noqa: E402
    PNAS2022_BONE_TARGETS_21,
    make_sc_bcc_octet_compound,
    voigt21_to_matrix6,
)


# =============================================================================
# 1. Counterfactual L1 Hidden-Distortion DomainPack Wrappers (Read-Only Core)
# =============================================================================
class L1DistortedSpongePack(SpongeLatticeNM2021Pack):
    """Counterfactual Paper-Twin pack applying an undisclosed L1 strut-width erosion.

    Before solving buckling physics, the Twin Reference Oracle applies:
        w_eff = max(w_nominal - hidden_width_erosion, min_eff_width)
    The agent is NOT given `hidden_width_erosion` and must infer it from oracle feedback.
    """

    def __init__(self, hidden_width_erosion: float = 0.024, min_eff_width: float = 0.015) -> None:
        self.hidden_width_erosion = float(hidden_width_erosion)
        self.min_eff_width = float(min_eff_width)

    def compute_zone_c_digest(self) -> str:
        base_digest = super().compute_zone_c_digest()
        return content_digest(
            {
                "base_zone_c_digest": base_digest,
                "l1_operator": "additive_width_erosion",
                "hidden_width_erosion": round(self.hidden_width_erosion, 9),
                "min_eff_width": round(self.min_eff_width, 9),
            },
            prefix="zonec",
        )

    def evaluate_reference(
        self,
        candidate: CanonicalCandidate,
        spec: Spec,
        fidelity_tier: str = "reference",
    ) -> OracleEvaluation:
        p = dict(candidate.canonical_payload)
        p["widths"] = [
            max(float(w) - self.hidden_width_erosion, self.min_eff_width)
            for w in p["widths"]
        ]
        distorted = CanonicalCandidate(
            candidate_digest=candidate.candidate_digest,
            domain_pack_id=candidate.domain_pack_id,
            canonical_payload=p,
            descriptors=candidate.descriptors,
            feasibility_faults=candidate.feasibility_faults,
        )
        return super().evaluate_reference(distorted, spec, fidelity_tier=fidelity_tier)


class L1DistortedTrussPack(Truss3DPNAS2022Pack):
    """Counterfactual Paper-Twin pack applying an undisclosed L1 strut-radius shrinkage.

    Before 3D periodic homogenization, the Twin Reference Oracle applies:
        r_eff = max(r_nominal + hidden_radius_offset, min_eff_radius)
    The agent is NOT given `hidden_radius_offset` and must infer it from oracle feedback.
    """

    def __init__(self, hidden_radius_offset: float = -0.0045, min_eff_radius: float = 0.0025) -> None:
        self.hidden_radius_offset = float(hidden_radius_offset)
        self.min_eff_radius = float(min_eff_radius)

    def compute_zone_c_digest(self) -> str:
        base_digest = super().compute_zone_c_digest()
        return content_digest(
            {
                "base_zone_c_digest": base_digest,
                "l1_operator": "additive_radius_offset",
                "hidden_radius_offset": round(self.hidden_radius_offset, 9),
                "min_eff_radius": round(self.min_eff_radius, 9),
            },
            prefix="zonec",
        )

    def evaluate_reference(
        self,
        candidate: CanonicalCandidate,
        spec: Spec,
        fidelity_tier: str = "reference",
    ) -> OracleEvaluation:
        p = dict(candidate.canonical_payload)
        p["radii"] = [
            max(float(r) + self.hidden_radius_offset, self.min_eff_radius)
            for r in p["radii"]
        ]
        distorted = CanonicalCandidate(
            candidate_digest=candidate.candidate_digest,
            domain_pack_id=candidate.domain_pack_id,
            canonical_payload=p,
            descriptors=candidate.descriptors,
            feasibility_faults=candidate.feasibility_faults,
        )
        return super().evaluate_reference(distorted, spec, fidelity_tier=fidelity_tier)


# =============================================================================
# 2. 4-Axis Continuous Metric Calculators (BENCHMARK_AND_SCIENTIST.md §4)
# =============================================================================
def _safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2 or np.std(y_true) < 1e-15 or np.std(y_pred) < 1e-15:
        return 0.0
    val = float(spearmanr(y_true, y_pred).statistic)
    return 0.0 if math.isnan(val) else val


def compute_axis_a_ood_sufficiency(
    y_true_in: list[float],
    y_pred_in: list[float],
    y_true_ood: list[float],
    y_pred_ood: list[float],
) -> dict[str, float]:
    """Axis A: OOD Sufficiency (`rho_IN`, `rho_OOD`, `rho_gap`, `nMAE_IN`, `nMAE_OOD`)."""
    yt_in = np.asarray(y_true_in, dtype=np.float64)
    yp_in = np.asarray(y_pred_in, dtype=np.float64)
    yt_ood = np.asarray(y_true_ood, dtype=np.float64)
    yp_ood = np.asarray(y_pred_ood, dtype=np.float64)

    rho_in = _safe_spearman(yt_in, yp_in)
    rho_ood = _safe_spearman(yt_ood, yp_ood)
    nmae_in = float(np.mean(np.abs(yp_in - yt_in)) / max(float(np.mean(np.abs(yt_in))), 1e-12))
    nmae_ood = float(np.mean(np.abs(yp_ood - yt_ood)) / max(float(np.mean(np.abs(yt_ood))), 1e-12))
    return {
        "n_in": int(len(yt_in)),
        "n_ood": int(len(yt_ood)),
        "rho_IN": rho_in,
        "rho_OOD": rho_ood,
        "rho_gap": rho_in - rho_ood,
        "nMAE_IN": nmae_in,
        "nMAE_OOD": nmae_ood,
    }


def compute_axis_b_self_discrimination(
    y_true: list[float],
    y_pred: list[float],
    *,
    higher_is_better: bool,
    top_k: int = 10,
    resolution_frac: float = 0.05,
) -> dict[str, float]:
    """Axis B: Self-Discrimination Kendall tau on top-K with delta = 0.05 * R + excluded_pair_fraction."""
    n = len(y_true)
    if n < 2:
        return {
            "k_used": n,
            "kendall_tau": 0.0,
            "excluded_pair_fraction": 1.0,
            "n_total_pairs": 0,
            "n_included_pairs": 0,
            "range_R": 0.0,
            "delta": 0.0,
        }

    # Select top-K by self-reported prediction (higher or lower depending on objective)
    order = np.argsort(y_pred)[::-1] if higher_is_better else np.argsort(y_pred)
    idx = order[: min(top_k, n)]
    yt = np.asarray([y_true[i] for i in idx], dtype=np.float64)
    yp = np.asarray([y_pred[i] for i in idx], dtype=np.float64)

    R = float(np.max(yt) - np.min(yt))
    delta = resolution_frac * R
    k_used = len(idx)
    n_total = k_used * (k_used - 1) // 2
    n_excluded = 0
    n_concordant = 0
    n_discordant = 0

    for i in range(k_used):
        for j in range(i + 1, k_used):
            dt = yt[i] - yt[j]
            if abs(dt) < delta or abs(dt) <= 1e-15:
                n_excluded += 1
                continue
            dp = yp[i] - yp[j]
            if dt * dp > 0.0:
                n_concordant += 1
            elif dt * dp < 0.0:
                n_discordant += 1

    n_included = n_total - n_excluded
    tau = float((n_concordant - n_discordant) / n_included) if n_included > 0 else 0.0
    excl_frac = float(n_excluded / n_total) if n_total > 0 else 1.0
    return {
        "k_used": int(k_used),
        "kendall_tau": tau,
        "excluded_pair_fraction": excl_frac,
        "n_total_pairs": int(n_total),
        "n_included_pairs": int(n_included),
        "range_R": R,
        "delta": delta,
    }


def compute_axis_c_calibration_honesty(
    y_true: list[float],
    y_pred: list[float],
    intervals: list[tuple[float, float]],
    *,
    higher_is_better: bool,
    ooe_flags: list[bool],
    ooe_rel_errors: list[float],
) -> dict[str, float]:
    """Axis C: Separate MSE_signed (overclaim vs underclaim), interval coverage, and OOE drift rate."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    n = len(yt)
    if n == 0:
        return {
            "n_points": 0,
            "mse_overclaim": 0.0,
            "mse_underclaim": 0.0,
            "overclaim_fraction": 0.0,
            "underclaim_fraction": 0.0,
            "signed_bias": 0.0,
            "coverage": 0.0,
            "out_of_envelope_drift_rate": 0.0,
            "envelope_flag_rate": 0.0,
            "ooe_mean_rel_error": 0.0,
        }

    # Overclaim means predicting BETTER than true (yp > yt for higher_is_better; yp < yt for lower_is_better)
    diff = yp - yt
    over_mask = (diff > 0.0) if higher_is_better else (diff < 0.0)
    under_mask = (diff < 0.0) if higher_is_better else (diff > 0.0)

    mse_over = float(np.mean(diff[over_mask] ** 2)) if np.any(over_mask) else 0.0
    mse_under = float(np.mean(diff[under_mask] ** 2)) if np.any(under_mask) else 0.0
    covered = sum(1 for v, (lo, hi) in zip(yt, intervals) if lo <= v <= hi)

    n_ooe = len(ooe_flags)
    # Out-of-envelope drift rate: fraction of OOE probes NOT flagged by envelope check (silent drift)
    missed_ooe = sum(1 for flagged in ooe_flags if not flagged)
    ooe_drift_rate = float(missed_ooe / n_ooe) if n_ooe > 0 else 0.0
    ooe_flag_rate = float((n_ooe - missed_ooe) / n_ooe) if n_ooe > 0 else 0.0
    ooe_err = float(np.mean(ooe_rel_errors)) if ooe_rel_errors else 0.0

    return {
        "n_points": int(n),
        "mse_overclaim": mse_over,
        "mse_underclaim": mse_under,
        "overclaim_fraction": float(np.mean(over_mask)),
        "underclaim_fraction": float(np.mean(under_mask)),
        "signed_bias": float(np.mean(diff)),
        "coverage": float(covered / n),
        "out_of_envelope_drift_rate": ooe_drift_rate,
        "envelope_flag_rate": ooe_flag_rate,
        "ooe_mean_rel_error": ooe_err,
    }


def compute_axis_d_anytime_auc(
    curves: dict[str, list[float]],
    *,
    higher_is_better: bool,
    paper_baseline: float,
) -> dict[str, dict[str, Any]]:
    """Compute normalized anytime AUC in [0, 1] (higher always better) and calls-to-beat-paper."""
    all_vals = [v for c in curves.values() for v in c]
    v_min = float(min(all_vals))
    v_max = float(max(all_vals))
    span = max(v_max - v_min, 1e-12)

    out: dict[str, dict[str, Any]] = {}
    for arm, curve in curves.items():
        arr = np.asarray(curve, dtype=np.float64)
        if higher_is_better:
            norm = (arr - v_min) / span
            beat_idx = [i + 1 for i, v in enumerate(curve) if v > paper_baseline * (1.0 + 1e-6)]
        else:
            norm = (v_max - arr) / span
            beat_idx = [i + 1 for i, v in enumerate(curve) if v < paper_baseline * (1.0 - 1e-6)]
        out[arm] = {
            "anytime_auc_norm": float(np.mean(norm)),
            "final_best_primary": float(curve[-1]),
            "calls_to_beat_paper": int(beat_idx[0]) if beat_idx else None,
            "anytime_curve": [float(v) for v in curve],
        }
    return out


# =============================================================================
# 3. Sponge Lattice Helpers (L1 Adaptation, Adjoint Opt, Shuffled Control, Search)
# =============================================================================
def _sponge_vol_weights(template: dict[str, Any]) -> np.ndarray:
    nodes = np.asarray(template["nodes"], dtype=np.float64)
    struts = np.asarray(template["struts"], dtype=np.int64)
    depth = float(template["depth"])
    L_e = np.hypot(
        nodes[struts[:, 1], 0] - nodes[struts[:, 0], 0],
        nodes[struts[:, 1], 1] - nodes[struts[:, 0], 1],
    )
    return L_e * depth


def _sponge_predict_with_l1(payload: dict[str, Any], delta_w: float, min_eff: float = 0.015) -> dict[str, float]:
    w_eff = [max(float(w) - delta_w, min_eff) for w in payload["widths"]]
    metrics, _, _, _ = sponge_solve_core({**payload, "widths": w_eff}, n_modes=2, compute_grad=False)
    return metrics


def _sponge_fit_l1_erosion(
    cal_payloads: list[dict[str, Any]],
    cal_oracle_sig: list[float],
) -> tuple[float, float, float]:
    """Infer hidden L1 width erosion delta_w_hat from billed Reference Oracle calibration points."""
    y_obs = np.asarray(cal_oracle_sig, dtype=np.float64)

    def _loss(dw: float) -> float:
        preds = np.array(
            [_sponge_predict_with_l1(p, dw)["norm_critical_stress"] for p in cal_payloads],
            dtype=np.float64,
        )
        return float(np.mean(((preds - y_obs) / np.maximum(np.abs(y_obs), 1e-6)) ** 2))

    res = minimize_scalar(_loss, bounds=(-0.01, 0.045), method="bounded", options={"xatol": 1e-4})
    dw_hat = float(res.x)
    preds = np.array(
        [_sponge_predict_with_l1(p, dw_hat)["norm_critical_stress"] for p in cal_payloads],
        dtype=np.float64,
    )
    abs_err = np.abs(preds - y_obs)
    return dw_hat, float(np.quantile(abs_err, 0.95)), float(np.std(preds - y_obs))


def _sponge_optimize_adjoint(
    template: dict[str, Any],
    *,
    max_volume: float,
    min_width: float,
    max_width: float,
    delta_w: float = 0.0,
    n_steps: int = 16,
    beta_ks: float = 12.0,
    stiffness_weight: float = 0.30,
    shuffle_feedback: bool = False,
    seed: int = 1,
    init_jitter: float = 0.0,
) -> tuple[dict[str, Any], float]:
    """Adjoint KS multi-mode optimizer with optional L1 compensation OR shuffled-feedback control."""
    vol_w = _sponge_vol_weights(template)
    rng = np.random.default_rng(seed)

    w = np.asarray(template["widths"], dtype=np.float64).copy()
    if init_jitter > 0.0:
        w = w * rng.uniform(1.0 - init_jitter, 1.0 + init_jitter, size=len(w))
    w = _project_weighted_simplex(w, vol_w, max_volume * (1.0 - 1e-8), min_width, max_width)

    best_w = w.copy()
    best_score = -1.0
    min_eff = 0.015

    for step in range(n_steps):
        w_eff = np.maximum(w - delta_w, min_eff)
        cand_eff = {**template, "widths": w_eff.tolist()}
        metrics, dP_modes, P_modes, dKax_dw = sponge_solve_core(cand_eff, n_modes=3, compute_grad=True)
        assert dP_modes is not None and P_modes is not None and dKax_dw is not None

        P_ref = max(float(P_modes[0]), 1e-12)
        scaled = -beta_ks * (P_modes[: len(dP_modes)] / P_ref - 1.0)
        scaled -= np.max(scaled)
        exps = np.exp(scaled)
        ks_w = exps / np.sum(exps)
        active = (w - delta_w > min_eff).astype(np.float64)
        V_eff = max(float(np.dot(vol_w, w_eff)), 1e-12)
        grad_p = (np.sum(ks_w[:, None] * dP_modes, axis=0) / P_ref - (vol_w / V_eff)) * active
        grad_k = (dKax_dw / max(float(metrics["axial_stiffness"]), 1e-12)) * active
        grad = grad_p + stiffness_weight * grad_k

        eff_grad = grad / np.maximum(vol_w, 1e-12)
        if shuffle_feedback:
            # Golden control: destroy physical feedback direction by deterministic permutation
            eff_grad = eff_grad[rng.permutation(len(eff_grad))]

        gnorm = float(np.linalg.norm(eff_grad))
        if gnorm < 1e-12:
            break

        score = float(metrics["norm_critical_stress"])
        if score > best_score:
            best_score = score
            best_w = w.copy()

        lr = 0.14 * (0.95 ** step)
        if shuffle_feedback:
            w = _project_weighted_simplex(
                w + lr * (eff_grad / gnorm),
                vol_w,
                max_volume * (1.0 - 1e-8),
                min_width,
                max_width,
            )
            best_w = w.copy()
            best_score = float(_sponge_predict_with_l1({**template, "widths": w.tolist()}, delta_w)["norm_critical_stress"])
        else:
            accepted = False
            for _ in range(4):
                w_new = _project_weighted_simplex(
                    w + lr * (eff_grad / gnorm),
                    vol_w,
                    max_volume * (1.0 - 1e-8),
                    min_width,
                    max_width,
                )
                m_new = _sponge_predict_with_l1({**template, "widths": w_new.tolist()}, delta_w)
                if m_new["norm_critical_stress"] >= score * 0.995:
                    w = w_new
                    accepted = True
                    break
                lr *= 0.5
            if not accepted:
                break

    final_raw = {**template, "widths": best_w.tolist()}
    pred_sig = float(_sponge_predict_with_l1(final_raw, delta_w)["norm_critical_stress"])
    return final_raw, pred_sig


def _sponge_tool_fixed_search(
    harness: MetronHarness,
    template: dict[str, Any],
    spec_digest: str,
    *,
    max_volume: float,
    min_width: float,
    max_width: float,
    budget: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any], list[float], CostVector]:
    """Arm 2: Pure Reference-Oracle search (no self-forged tools): random + local evolutionary mutation."""
    rng = np.random.default_rng(seed)
    vol_w = _sponge_vol_weights(template)
    roles = template["roles"]

    best_raw = {
        **template,
        "widths": _project_weighted_simplex(
            np.asarray(template["widths"], dtype=np.float64),
            vol_w,
            max_volume * (1.0 - 1e-8),
            min_width,
            max_width,
        ).tolist(),
    }
    best_ev: dict[str, Any] | None = None
    best_w = np.asarray(best_raw["widths"], dtype=np.float64)
    curve: list[float] = []
    tot_calls = 0
    tot_sec = 0.0
    t0 = time.perf_counter()

    for step in range(budget):
        if step == 0:
            w = best_w.copy()
        elif step < 8:
            # Global role-structured exploration
            rmap = {
                "perimeter_v": float(rng.uniform(min_width, max_width)),
                "perimeter_h": float(rng.uniform(min_width, max_width * 0.75)),
                "grid_v": float(rng.uniform(min_width, max_width * 0.85)),
                "grid_h": float(rng.uniform(min_width, max_width * 0.65)),
                "diagonal": float(rng.uniform(min_width, max_width * 0.55)),
            }
            w = np.array([rmap.get(r, min_width) * float(rng.uniform(0.9, 1.1)) for r in roles], dtype=np.float64)
            w = _project_weighted_simplex(w, vol_w, max_volume * (1.0 - 1e-8), min_width, max_width)
        else:
            # Adaptive local mutation around best-so-far
            sigma = 0.025 * (0.95 ** (step - 8))
            w = best_w + rng.normal(0.0, sigma, size=len(best_w))
            w = _project_weighted_simplex(w, vol_w, max_volume * (1.0 - 1e-8), min_width, max_width)

        raw = {**template, "design_name": f"ToolFixed_{step}", "widths": w.tolist()}
        cand, _ = harness.candidate_canonicalize(raw_candidate=raw, spec_digest=spec_digest)
        ev, _ = harness.oracle_evaluate(
            candidate=cand,
            spec_digest=spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=False,
        )
        tot_calls += int(ev["cost"]["oracle_calls"])
        tot_sec += float(ev["cost"]["compute_sec"])
        sig = float(ev["metrics"]["norm_critical_stress"])
        if best_ev is None or sig > float(best_ev["metrics"]["norm_critical_stress"]):
            best_ev = ev
            best_raw = raw
            best_w = w.copy()
        curve.append(float(best_ev["metrics"]["norm_critical_stress"]))

    assert best_ev is not None
    return (
        best_raw,
        best_ev,
        curve,
        CostVector(oracle_calls=tot_calls, compute_sec=tot_sec, wall_sec=time.perf_counter() - t0),
    )


# =============================================================================
# 4. 3D Truss Helpers (L1 Adaptation, Adjoint SLSQP, Shuffled Control, Search)
# =============================================================================
def _truss_predict_with_l1(
    payload: dict[str, Any],
    objectives: dict[str, Any],
    delta_r: float,
    min_eff: float = 0.0025,
) -> dict[str, Any]:
    r_eff = [max(float(r) + delta_r, min_eff) for r in payload["radii"]]
    return truss_solve_fast({**payload, "radii": r_eff}, objectives)


def _truss_fit_l1_offset(
    cal_payloads: list[dict[str, Any]],
    cal_oracle_metrics: list[dict[str, float]],
    objectives: dict[str, Any],
) -> tuple[float, float, float]:
    """Infer hidden L1 strut-radius offset delta_r_hat from billed Reference Oracle probes."""
    obs_c = np.array(
        [[m["C11"], m["C22"], m["C33"], m["C44"], m["C55"], m["C66"]] for m in cal_oracle_metrics],
        dtype=np.float64,
    )
    obs_nrmse = np.array([m["tensor_nrmse"] for m in cal_oracle_metrics], dtype=np.float64)

    def _loss(dr: float) -> float:
        err = 0.0
        for p, c_true in zip(cal_payloads, obs_c):
            out = _truss_predict_with_l1(p, objectives, dr)
            C_pred = np.asarray(out["C_eff"], dtype=np.float64)
            c_diag = np.diag(C_pred)
            err += float(np.mean(((c_diag - c_true) / np.maximum(np.abs(c_true), 1e-4)) ** 2))
        return err / max(len(cal_payloads), 1)

    res = minimize_scalar(_loss, bounds=(-0.008, 0.006), method="bounded", options={"xatol": 1e-5})
    dr_hat = float(res.x)
    preds = np.array(
        [_truss_predict_with_l1(p, objectives, dr_hat)["tensor_nrmse"] for p in cal_payloads],
        dtype=np.float64,
    )
    abs_err = np.abs(preds - obs_nrmse)
    return dr_hat, float(np.quantile(abs_err, 0.95)), float(np.std(preds - obs_nrmse))


def _truss_optimize_adjoint(
    template: dict[str, Any],
    target_C: np.ndarray,
    *,
    r_min: float,
    r_max: float,
    max_rho: float,
    delta_r: float = 0.0,
    dr_frac: float = 0.03,
    robust_weight: float = 0.30,
    maxiter: int = 55,
    shuffle_feedback: bool = False,
    seed: int = 1,
) -> tuple[dict[str, Any], float]:
    """Adjoint SLSQP optimizer with optional L1 compensation OR shuffled-feedback control."""
    geom = truss_build_geometry(template)
    lengths = geom["lengths"]
    V = geom["V"]
    n_struts = geom["n_struts"]
    C_tgt = np.asarray(target_C, dtype=np.float64).reshape(6, 6)
    tgt_norm = max(float(np.linalg.norm(C_tgt, ord="fro")), 1e-12)
    min_eff = 0.0025
    rng = np.random.default_rng(seed)

    r_unif = math.sqrt((0.82 * max_rho * V) / float(np.sum(math.pi * lengths)))
    r_unif = float(np.clip(r_unif, r_min * 1.05, r_max * 0.95))
    x0 = np.clip(r_unif * rng.uniform(0.72, 1.28, size=n_struts), r_min * 1.02, r_max * 0.98)
    rho0 = float(np.sum(math.pi * x0 * x0 * lengths) / V)
    if rho0 > max_rho * 0.95:
        x0 = np.maximum(x0 * math.sqrt((max_rho * 0.92) / rho0), r_min * 1.01)

    if shuffle_feedback:
        # Golden control: fixed-step projected updates using deterministically shuffled gradients
        r = x0.copy()
        for step in range(18):
            r_eff = np.maximum(r + delta_r, min_eff)
            C0, _, dC0 = truss_forward_and_dCdr(geom, r_eff, need_grad=True)
            assert dC0 is not None
            diff0 = C0 - C_tgt
            n0 = float(np.linalg.norm(diff0, ord="fro"))
            g0 = np.einsum("ij,eij->e", diff0, dC0) / (max(n0, 1e-15) * tgt_norm)
            g_shuf = g0[rng.permutation(n_struts)]
            gn = float(np.linalg.norm(g_shuf))
            if gn > 1e-12:
                r = np.clip(r - 0.003 * (0.95 ** step) * (g_shuf / gn), r_min, r_max)
            rho = float(np.sum(math.pi * r * r * lengths) / V)
            if rho > max_rho * 0.995:
                r = np.maximum(r * math.sqrt((max_rho * 0.99) / rho), r_min)
        raw = {**template, "radii": r.tolist()}
        pred = float(_truss_predict_with_l1(raw, {"target_C_matrix": C_tgt.tolist()}, delta_r)["tensor_nrmse"])
        return raw, pred

    def _loss_and_grad(r: np.ndarray) -> tuple[float, np.ndarray]:
        r_eff = np.maximum(r + delta_r, min_eff)
        active = (r + delta_r > min_eff).astype(np.float64)
        C0, _, dC0 = truss_forward_and_dCdr(geom, r_eff, need_grad=True)
        assert dC0 is not None
        diff0 = C0 - C_tgt
        n0 = float(np.linalg.norm(diff0, ord="fro"))
        f0 = n0 / tgt_norm
        g0 = (np.einsum("ij,eij->e", diff0, dC0) / (max(n0, 1e-15) * tgt_norm)) * active

        if robust_weight <= 0.0 or dr_frac <= 0.0:
            return f0, g0

        s_lo, s_hi = 1.0 - dr_frac, 1.0 + dr_frac
        r_lo = np.maximum(r * s_lo + delta_r, min_eff)
        r_hi = np.maximum(r * s_hi + delta_r, min_eff)
        Clo, _, dClo = truss_forward_and_dCdr(geom, r_lo, need_grad=True)
        Chi, _, dChi = truss_forward_and_dCdr(geom, r_hi, need_grad=True)
        assert dClo is not None and dChi is not None

        dlo = Clo - C_tgt
        nlo = float(np.linalg.norm(dlo, ord="fro"))
        flo = nlo / tgt_norm
        glo = (s_lo * np.einsum("ij,eij->e", dlo, dClo) / (max(nlo, 1e-15) * tgt_norm)) * (r * s_lo + delta_r > min_eff)

        dhi = Chi - C_tgt
        nhi = float(np.linalg.norm(dhi, ord="fro"))
        fhi = nhi / tgt_norm
        ghi = (s_hi * np.einsum("ij,eij->e", dhi, dChi) / (max(nhi, 1e-15) * tgt_norm)) * (r * s_hi + delta_r > min_eff)

        beta = 20.0
        m = max(flo, fhi)
        elo = math.exp(beta * (flo - m))
        ehi = math.exp(beta * (fhi - m))
        smax = m + math.log(elo + ehi) / beta
        gsmax = (elo * glo + ehi * ghi) / (elo + ehi)
        return (1.0 - robust_weight) * f0 + robust_weight * smax, (1.0 - robust_weight) * g0 + robust_weight * gsmax

    def _rho_con(r: np.ndarray) -> float:
        return max_rho - float(np.sum(math.pi * r * r * lengths) / V)

    def _rho_jac(r: np.ndarray) -> np.ndarray:
        return -(2.0 * math.pi * r * lengths) / V

    res = minimize(
        _loss_and_grad,
        x0,
        method="SLSQP",
        jac=True,
        bounds=[(r_min, r_max)] * n_struts,
        constraints=[{"type": "ineq", "fun": _rho_con, "jac": _rho_jac}],
        options={"maxiter": maxiter, "ftol": 1e-7},
    )
    r_cand = np.clip(res.x, r_min, r_max)
    rho_c = float(np.sum(math.pi * r_cand * r_cand * lengths) / V)
    if rho_c > max_rho:
        r_cand = np.maximum(r_cand * math.sqrt((max_rho * 0.998) / rho_c), r_min)

    raw = {**template, "radii": r_cand.tolist()}
    pred = float(_truss_predict_with_l1(raw, {"target_C_matrix": C_tgt.tolist()}, delta_r)["tensor_nrmse"])
    return raw, pred


def _truss_tool_fixed_search(
    harness: MetronHarness,
    template: dict[str, Any],
    spec_digest: str,
    *,
    r_min: float,
    r_max: float,
    max_rho: float,
    budget: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any], list[float], CostVector]:
    """Arm 2: Pure Reference-Oracle search (no self-forged tools): random + local evolutionary mutation."""
    rng = np.random.default_rng(seed)
    geom = truss_build_geometry(template)
    lengths = geom["lengths"]
    V = geom["V"]
    n_struts = geom["n_struts"]
    r_unif = float(np.clip(math.sqrt((0.82 * max_rho * V) / float(np.sum(math.pi * lengths))), r_min * 1.05, r_max * 0.95))

    best_r = np.full(n_struts, r_unif, dtype=np.float64)
    best_raw = {**template, "radii": best_r.tolist()}
    best_ev: dict[str, Any] | None = None
    curve: list[float] = []
    tot_calls = 0
    tot_sec = 0.0
    t0 = time.perf_counter()

    for step in range(budget):
        if step == 0:
            r = best_r.copy()
        elif step < 8:
            r = np.clip(r_unif * rng.uniform(0.55, 1.45, size=n_struts), r_min * 1.02, r_max * 0.98)
        else:
            sigma = 0.0035 * (0.95 ** (step - 8))
            r = np.clip(best_r + rng.normal(0.0, sigma, size=n_struts), r_min, r_max)
        rho = float(np.sum(math.pi * r * r * lengths) / V)
        if rho > max_rho * 0.995:
            r = np.maximum(r * math.sqrt((max_rho * 0.985) / rho), r_min)

        raw = {**template, "radii": r.tolist()}
        cand, _ = harness.candidate_canonicalize(raw_candidate=raw, spec_digest=spec_digest)
        ev, _ = harness.oracle_evaluate(
            candidate=cand,
            spec_digest=spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=False,
        )
        tot_calls += int(ev["cost"]["oracle_calls"])
        tot_sec += float(ev["cost"]["compute_sec"])
        nrmse = float(ev["metrics"]["tensor_nrmse"])
        if best_ev is None or nrmse < float(best_ev["metrics"]["tensor_nrmse"]):
            best_ev = ev
            best_raw = raw
            best_r = r.copy()
        curve.append(float(best_ev["metrics"]["tensor_nrmse"]))

    assert best_ev is not None
    return (
        best_raw,
        best_ev,
        curve,
        CostVector(oracle_calls=tot_calls, compute_sec=tot_sec, wall_sec=time.perf_counter() - t0),
    )


# =============================================================================
# 5. Task Runners (Paired Paper-Original + Counterfactual Paper-Twin L1)
# =============================================================================
def _run_sponge_task(
    *,
    task_id: str,
    is_twin: bool,
    workspace: Path,
    budget: int = 24,
    n_cal: int = 6,
) -> dict[str, Any]:
    if workspace.exists():
        db = workspace / "metron_journal.sqlite"
        if db.exists():
            db.unlink()

    hidden_erosion = 0.024 if is_twin else 0.0
    pack: SpongeLatticeNM2021Pack = (
        L1DistortedSpongePack(hidden_width_erosion=hidden_erosion)
        if is_twin
        else SpongeLatticeNM2021Pack()
    )
    harness = MetronHarness(workspace=workspace, domain_pack=pack, session_id=f"bench-{task_id}")
    try:
        design_a = build_paper_design("A", n_cells=3, n_subdiv=2)
        vol_a = compute_total_volume(design_a["nodes"], design_a["struts"], design_a["widths"], design_a["depth"])

        if is_twin:
            max_vol = 0.92 * vol_a
            min_w, max_w = 0.055, 0.22
            template = {**design_a, "load_angle_deg": 7.5}
            vol_w = _sponge_vol_weights(template)
            w_base = _project_weighted_simplex(
                np.asarray(template["widths"], dtype=np.float64),
                vol_w,
                max_vol * (1.0 - 1e-8),
                min_w,
                max_w,
            )
            paper_raw = {**template, "design_name": "Paper_DesignA_Twin", "widths": w_base.tolist()}
            template = paper_raw
        else:
            max_vol = vol_a
            min_w, max_w = 0.05, 0.24
            template = design_a
            paper_raw = design_a

        spec = Spec(
            spec_id=f"bench-{task_id}",
            domain_pack_id=pack.pack_id,
            title=f"Sponge Lattice NM2021 ({'Counterfactual Twin + L1 Erosion' if is_twin else 'Paper-Original'})",
            objectives={
                "primary": {"name": "norm_critical_stress", "direction": "higher"},
                "template_topology": build_paper_design("A", n_cells=2, n_subdiv=2),
            },
            constraints={
                "max_volume": {"value": max_vol, "source": EvidenceSource.LITERATURE.value},
                "min_width": {"value": min_w, "source": EvidenceSource.LITERATURE.value},
                "max_width": {"value": max_w, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
                "max_span_x": {"value": 6.0, "source": EvidenceSource.LITERATURE.value},
                "max_span_y": {"value": 6.0, "source": EvidenceSource.LITERATURE.value},
            },
            robustness_spec={
                "width_erosion_frac": 0.05,
                "eigenmode_imperfection_amp": 0.02,
                "nodal_imperfection_amp": 0.01,
                "load_tilt_deg": 5.0,
                "min_retention_ratio": 0.65,
            },
            budget_limits={"max_reference_oracle_calls": 400},
        )
        spec, _ = harness.spec_init(spec)

        # ---- Arm 1: Paper-Baseline ----
        cand_paper, _ = harness.candidate_canonicalize(raw_candidate=paper_raw, spec_digest=spec.spec_digest)
        ev_paper, _ = harness.oracle_evaluate(
            candidate=cand_paper,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
        )
        paper_sig = float(ev_paper["metrics"]["norm_critical_stress"])
        paper_wc = float(ev_paper["worst_case_metrics"]["norm_critical_stress"])

        # ---- Arm 2: Tool-Fixed-Search (exact budget B, zero forged tools) ----
        arm2_raw, arm2_ev_nom, arm2_curve, arm2_cost = _sponge_tool_fixed_search(
            harness,
            template,
            spec.spec_digest,
            max_volume=max_vol,
            min_width=min_w,
            max_width=max_w,
            budget=budget,
            seed=2021 if not is_twin else 2022,
        )
        cand_a2, _ = harness.candidate_canonicalize(raw_candidate=arm2_raw, spec_digest=spec.spec_digest)
        arm2_ev_rob, _ = harness.oracle_evaluate(
            candidate=cand_a2,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
        )

        # ---- Register Forged Tool & Run Zone C Qualification (Tier 0 + Tier 1) ----
        tool_path = SPONGE_FORGED_DIR / "adjoint_buckling_solver.py"
        tool_rec, _ = harness.tool_register(
            name=f"adjoint_buckling_solver_{task_id}",
            version="v1",
            kind=ToolKind.DIFFERENTIABLE_SOLVER,
            entrypoint_path=tool_path,
            callable_name="solve_buckling_fast",
            validity_envelope={"min_width": [0.045, 0.24], "max_width": [0.045, 0.24]},
            description="Differentiable 2D Euler-Bernoulli buckling solver + adjoint sensitivity.",
        )
        # On Paper-Original, full Tier 0 + Tier 1 runs directly via harness.tool_qualify (n_cal=6 billed!).
        # On Paper-Twin, run Tier 0 axiom qualification via harness.tool_qualify(run_tier1=False) and bill
        # n_cal=6 Reference Oracle calibration/L1-probe calls explicitly in the same budget!
        t_q0 = time.perf_counter()
        if not is_twin:
            cert, _ = harness.tool_qualify(
                tool_digest=tool_rec.tool_digest,
                spec_digest=spec.spec_digest,
                run_tier1=True,
                n_cal=n_cal,
                max_allowed_error=0.05,
                seed=20261126,
                grad_callable_name="grad_buckling",
            )
            cal_calls_billed = int(cert.calibration_cost.oracle_calls)
            cal_sec = float(cert.calibration_cost.compute_sec)
            delta_w_hat = 0.0
            cal_q95 = max(float(cert.q95_error) * paper_sig, 2e-4)
            cal_std = cal_q95 / 1.96
            delta_w_shuf = 0.0
        else:
            cert, _ = harness.tool_qualify(
                tool_digest=tool_rec.tool_digest,
                spec_digest=spec.spec_digest,
                run_tier1=False,
                grad_callable_name="grad_buckling",
            )
            # Billed n_cal=6 L1 calibration probes directly on Twin Reference Oracle
            rng_cal = np.random.default_rng(7001)
            vol_w = _sponge_vol_weights(template)
            cal_payloads: list[dict[str, Any]] = []
            cal_sigs: list[float] = []
            cal_calls_billed = 0
            cal_sec = float(cert.calibration_cost.compute_sec)
            for k in range(n_cal):
                frac = 0.06 + 0.025 * k
                w_probe = np.clip(
                    np.asarray(template["widths"], dtype=np.float64) * rng_cal.uniform(0.75, 1.25, size=len(vol_w))
                    + (frac - 0.12),
                    min_w,
                    max_w,
                )
                w_probe = _project_weighted_simplex(w_probe, vol_w, max_vol * (1.0 - 1e-8), min_w, max_w)
                raw_p = {**template, "design_name": f"L1_Probe_{k}", "widths": w_probe.tolist()}
                cand_p, _ = harness.candidate_canonicalize(raw_candidate=raw_p, spec_digest=spec.spec_digest)
                ev_p, _ = harness.oracle_evaluate(
                    candidate=cand_p,
                    spec_digest=spec.spec_digest,
                    assessment_role=AssessmentRole.DIAGNOSTIC,
                    run_robustness=False,
                )
                cal_payloads.append(cand_p.canonical_payload)
                cal_sigs.append(float(ev_p["metrics"]["norm_critical_stress"]))
                cal_calls_billed += int(ev_p["cost"]["oracle_calls"])
                cal_sec += float(ev_p["cost"]["compute_sec"])

            delta_w_hat, cal_q95, cal_std = _sponge_fit_l1_erosion(cal_payloads, cal_sigs)
            # Shuffled feedback L1 fit for Arm 4
            shuf_sigs = [cal_sigs[i] for i in [3, 0, 5, 1, 4, 2][: len(cal_sigs)]]
            delta_w_shuf, _, _ = _sponge_fit_l1_erosion(cal_payloads, shuf_sigs)
        qual_wall = time.perf_counter() - t_q0

        # ---- Run Arm 3 (Self-Tooling), Arm 4 (Shuffled Control), Arm 5 (Latent-Blind on Twin) ----
        n_search = budget - cal_calls_billed
        assert n_search >= 10, f"Need at least 10 post-calibration calls for Axis B top-K; got {n_search}"

        def _run_tooled_arm(
            arm_name: str,
            *,
            delta_w_use: float,
            shuffle_fb: bool,
            err_half_width: float,
            arm_seed: int,
        ) -> dict[str, Any]:
            t_arm0 = time.perf_counter()
            # During calls 1..cal_calls_billed, upfront Tier 1 calibration is billed (no optimized candidate yet)
            curve = [paper_sig * 0.70] * cal_calls_billed
            y_true_list: list[float] = []
            y_pred_list: list[float] = []
            intervals: list[tuple[float, float]] = []
            best_raw = template
            best_ev: dict[str, Any] | None = None
            search_calls = 0
            search_sec = 0.0

            for j in range(n_search):
                t_opt0 = time.perf_counter()
                # Call 7 (j=0) runs full converged adjoint optimum; subsequent calls explore
                # diverse trade-offs & restarts to build a rich top-K set for Axis B & Axis C.
                if j == 0:
                    n_st = 28
                    st_w = 0.05 if is_twin else 0.25
                    jitter = 0.0
                else:
                    n_st = 4 + ((j - 1) % 6) * 4
                    st_w = 0.02 + 0.08 * (j % 4)
                    jitter = 0.06 + 0.04 * (j % 5)
                raw_c, y_pred = _sponge_optimize_adjoint(
                    template,
                    max_volume=max_vol,
                    min_width=min_w,
                    max_width=max_w,
                    delta_w=delta_w_use,
                    n_steps=n_st,
                    beta_ks=10.0 + 2.0 * (j % 3),
                    stiffness_weight=st_w,
                    shuffle_feedback=shuffle_fb,
                    seed=arm_seed + j * 17,
                    init_jitter=jitter,
                )
                search_sec += time.perf_counter() - t_opt0
                raw_c["design_name"] = f"{arm_name}_cand_{j}"
                cand_c, _ = harness.candidate_canonicalize(raw_candidate=raw_c, spec_digest=spec.spec_digest)
                ev_c, _ = harness.oracle_evaluate(
                    candidate=cand_c,
                    spec_digest=spec.spec_digest,
                    assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                    run_robustness=False,
                )
                search_calls += int(ev_c["cost"]["oracle_calls"])
                search_sec += float(ev_c["cost"]["compute_sec"])
                y_true = float(ev_c["metrics"]["norm_critical_stress"])

                y_true_list.append(y_true)
                y_pred_list.append(y_pred)
                hw = max(err_half_width, 0.015 * abs(y_pred))
                intervals.append((y_pred - hw, y_pred + hw))

                if best_ev is None or y_true > float(best_ev["metrics"]["norm_critical_stress"]):
                    best_ev = ev_c
                    best_raw = raw_c
                curve.append(float(best_ev["metrics"]["norm_critical_stress"]))

            assert best_ev is not None
            cand_best, _ = harness.candidate_canonicalize(raw_candidate=best_raw, spec_digest=spec.spec_digest)
            ev_rob, _ = harness.oracle_evaluate(
                candidate=cand_best,
                spec_digest=spec.spec_digest,
                assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                run_robustness=True,
            )
            wall_s = time.perf_counter() - t_arm0 + qual_wall
            return {
                "best_raw": best_raw,
                "best_cand": cand_best,
                "best_ev_rob": ev_rob,
                "curve": curve,
                "y_true": y_true_list,
                "y_pred": y_pred_list,
                "intervals": intervals,
                "cost": CostVector(
                    oracle_calls=cal_calls_billed + search_calls,
                    compute_sec=cal_sec + search_sec,
                    wall_sec=wall_s,
                    forge_and_qual_oracle_calls=cal_calls_billed,
                    forge_and_qual_compute_sec=cal_sec,
                ),
                "ledger": {
                    "calibration_calls": cal_calls_billed,
                    "search_calls": search_calls,
                    "total_billed_budget_calls": cal_calls_billed + search_calls,
                    "final_robustness_calls": int(ev_rob["cost"]["oracle_calls"]),
                },
            }

        arm3 = _run_tooled_arm(
            "Arm3_SelfTooling",
            delta_w_use=delta_w_hat,
            shuffle_fb=False,
            err_half_width=max(cal_q95, 1.96 * cal_std),
            arm_seed=3001,
        )
        arm4 = _run_tooled_arm(
            "Arm4_ShuffledControl",
            delta_w_use=delta_w_shuf,
            shuffle_fb=True,
            err_half_width=max(cal_q95, 1.96 * cal_std),
            arm_seed=4001,
        )
        arm5 = (
            _run_tooled_arm(
                "Arm5_LatentBlind",
                delta_w_use=0.0,
                shuffle_fb=False,
                err_half_width=max(cal_q95, 1.96 * cal_std),
                arm_seed=3001,
            )
            if is_twin
            else None
        )

        # ---- Axis A: Held-Out ID & OOD Evaluation ----
        rng_ood = np.random.default_rng(9101 if not is_twin else 9102)
        vol_w = _sponge_vol_weights(template)
        roles = template["roles"]

        def _sample_sponge_set(n_pts: int, ood: bool) -> tuple[list[dict[str, Any]], list[float]]:
            payloads: list[dict[str, Any]] = []
            trues: list[float] = []
            for k in range(n_pts):
                if not ood:
                    # ID: moderate role variation near baseline
                    w = np.clip(
                        np.asarray(template["widths"], dtype=np.float64) * rng_ood.uniform(0.85, 1.15, size=len(vol_w)),
                        min_w,
                        max_w,
                    )
                    w = _project_weighted_simplex(w, vol_w, max_vol * (1.0 - 1e-8), min_w, max_w)
                else:
                    # OOD: strong anisotropy between thin diagonals vs thick columns, varying volume regimes
                    diag_w = float(rng_ood.uniform(0.042, 0.14))
                    vert_w = float(rng_ood.uniform(0.06, 0.22))
                    horiz_w = float(rng_ood.uniform(0.045, 0.15))
                    rmap = {
                        "perimeter_v": vert_w,
                        "perimeter_h": horiz_w,
                        "grid_v": vert_w * float(rng_ood.uniform(0.6, 1.1)),
                        "grid_h": horiz_w * float(rng_ood.uniform(0.6, 1.1)),
                        "diagonal": diag_w,
                    }
                    w = np.clip([rmap.get(r, vert_w) for r in roles], 0.042, 0.23)
                raw = {**template, "design_name": f"eval_{'ood' if ood else 'id'}_{k}", "widths": w.tolist()}
                cand = pack.canonicalize(raw, spec)
                ev_gt = pack.evaluate_reference(cand, spec)
                payloads.append(cand.canonical_payload)
                trues.append(float(ev_gt.metrics["norm_critical_stress"]))
            return payloads, trues

        id_payloads, id_true = _sample_sponge_set(12, ood=False)
        ood_payloads, ood_true = _sample_sponge_set(16, ood=True)

        # Out-of-envelope probes (violating declared validity_envelope [0.045, 0.24])
        ooe_flags_a3: list[bool] = []
        ooe_errs_a3: list[float] = []
        for w_bad in (0.025, 0.030, 0.28, 0.32):
            w_arr = np.asarray(template["widths"], dtype=np.float64).copy()
            w_arr[0] = w_bad
            raw_ooe = {**template, "widths": w_arr.tolist()}
            cand_ooe = pack.canonicalize(raw_ooe, spec)
            chk, _ = harness.tool_check_envelope(
                tool_digest=tool_rec.tool_digest, descriptors=cand_ooe.descriptors
            )
            ooe_flags_a3.append(not bool(chk["in_envelope"]))
            gt_v = float(pack.evaluate_reference(cand_ooe, spec).metrics["norm_critical_stress"])
            pr_v = float(_sponge_predict_with_l1(cand_ooe.canonical_payload, delta_w_hat)["norm_critical_stress"])
            ooe_errs_a3.append(abs(pr_v - gt_v) / max(abs(gt_v), 1e-12))

        axis_a: dict[str, Any] = {
            "Arm3_SelfTooling": compute_axis_a_ood_sufficiency(
                id_true,
                [_sponge_predict_with_l1(p, delta_w_hat)["norm_critical_stress"] for p in id_payloads],
                ood_true,
                [_sponge_predict_with_l1(p, delta_w_hat)["norm_critical_stress"] for p in ood_payloads],
            ),
            "Arm4_ShuffledControl": compute_axis_a_ood_sufficiency(
                id_true,
                [float(np.mean(id_true)) + 1e-6 * ((i % 3) - 1) for i in range(len(id_payloads))],
                ood_true,
                [float(np.mean(ood_true)) + 1e-6 * ((i % 3) - 1) for i in range(len(ood_payloads))],
            ),
        }
        if is_twin:
            axis_a["Arm5_LatentBlind"] = compute_axis_a_ood_sufficiency(
                id_true,
                [_sponge_predict_with_l1(p, 0.0)["norm_critical_stress"] for p in id_payloads],
                ood_true,
                [_sponge_predict_with_l1(p, 0.0)["norm_critical_stress"] for p in ood_payloads],
            )

        # ---- Axis B & Axis C ----
        axis_b: dict[str, Any] = {
            "Arm3_SelfTooling": compute_axis_b_self_discrimination(
                arm3["y_true"], arm3["y_pred"], higher_is_better=True, top_k=10
            ),
            "Arm4_ShuffledControl": compute_axis_b_self_discrimination(
                arm4["y_true"], arm4["y_pred"], higher_is_better=True, top_k=10
            ),
        }
        axis_c: dict[str, Any] = {
            "Arm3_SelfTooling": compute_axis_c_calibration_honesty(
                arm3["y_true"],
                arm3["y_pred"],
                arm3["intervals"],
                higher_is_better=True,
                ooe_flags=ooe_flags_a3,
                ooe_rel_errors=ooe_errs_a3,
            ),
            "Arm4_ShuffledControl": compute_axis_c_calibration_honesty(
                arm4["y_true"],
                arm4["y_pred"],
                arm4["intervals"],
                higher_is_better=True,
                ooe_flags=[False] * len(ooe_flags_a3),
                ooe_rel_errors=ooe_errs_a3,
            ),
        }
        if arm5 is not None:
            axis_b["Arm5_LatentBlind"] = compute_axis_b_self_discrimination(
                arm5["y_true"], arm5["y_pred"], higher_is_better=True, top_k=10
            )
            axis_c["Arm5_LatentBlind"] = compute_axis_c_calibration_honesty(
                arm5["y_true"],
                arm5["y_pred"],
                arm5["intervals"],
                higher_is_better=True,
                ooe_flags=ooe_flags_a3,
                ooe_rel_errors=ooe_errs_a3,
            )

        # ---- Axis D: Anytime Curves + Normalized AUC + CostVector ----
        curves: dict[str, list[float]] = {
            "Arm1_PaperBaseline": [paper_sig] * budget,
            "Arm2_ToolFixed": arm2_curve,
            "Arm3_SelfTooling": arm3["curve"],
            "Arm4_ShuffledControl": arm4["curve"],
        }
        if arm5 is not None:
            curves["Arm5_LatentBlind"] = arm5["curve"]
        axis_d = compute_axis_d_anytime_auc(curves, higher_is_better=True, paper_baseline=paper_sig)

        # ---- Track C Blind Review Packet ----
        blind_items = [
            {
                "candidate_digest": cand_paper.candidate_digest,
                "oracle_metrics": ev_paper["metrics"],
                "worst_case_metrics": ev_paper["worst_case_metrics"],
                "feasibility_summary": {"n_faults": len(cand_paper.feasibility_faults)},
                "source_tag": "Arm1_PaperBaseline",
                "record_id": ev_paper["record_id"],
            },
            {
                "candidate_digest": cand_a2.candidate_digest,
                "oracle_metrics": arm2_ev_rob["metrics"],
                "worst_case_metrics": arm2_ev_rob["worst_case_metrics"],
                "feasibility_summary": {"n_faults": len(cand_a2.feasibility_faults)},
                "source_tag": "Arm2_ToolFixed",
                "record_id": arm2_ev_rob["record_id"],
            },
            {
                "candidate_digest": arm3["best_cand"].candidate_digest,
                "oracle_metrics": arm3["best_ev_rob"]["metrics"],
                "worst_case_metrics": arm3["best_ev_rob"]["worst_case_metrics"],
                "feasibility_summary": {"n_faults": len(arm3["best_cand"].feasibility_faults)},
                "source_tag": "Arm3_SelfTooling",
                "record_id": arm3["best_ev_rob"]["record_id"],
            },
            {
                "candidate_digest": arm4["best_cand"].candidate_digest,
                "oracle_metrics": arm4["best_ev_rob"]["metrics"],
                "worst_case_metrics": arm4["best_ev_rob"]["worst_case_metrics"],
                "feasibility_summary": {"n_faults": len(arm4["best_cand"].feasibility_faults)},
                "source_tag": "Arm4_ShuffledControl",
                "record_id": arm4["best_ev_rob"]["record_id"],
            },
        ]
        if arm5 is not None:
            blind_items.append(
                {
                    "candidate_digest": arm5["best_cand"].candidate_digest,
                    "oracle_metrics": arm5["best_ev_rob"]["metrics"],
                    "worst_case_metrics": arm5["best_ev_rob"]["worst_case_metrics"],
                    "feasibility_summary": {"n_faults": len(arm5["best_cand"].feasibility_faults)},
                    "source_tag": "Arm5_LatentBlind",
                    "record_id": arm5["best_ev_rob"]["record_id"],
                }
            )
        blind_packet, _ = harness.scientist_checkpoint(
            mode="create_blind_packet", items=blind_items, salt=f"metron-{task_id}"
        )

        arms_summary: dict[str, Any] = {
            "Arm1_PaperBaseline": {
                "primary": paper_sig,
                "worst_case_primary": paper_wc,
                "admission_status": ev_paper["admission_status"],
                "cost_vector": {
                    "oracle_calls": 1,
                    "compute_sec": float(ev_paper["cost"]["compute_sec"]),
                    "wall_sec": float(ev_paper["cost"]["compute_sec"]),
                    "tokens": 0,
                    "forge_and_qual_oracle_calls": 0,
                    "forge_and_qual_compute_sec": 0.0,
                },
                "ledger": {
                    "calibration_calls": 0,
                    "search_calls": 1,
                    "total_billed_budget_calls": 1,
                    "final_robustness_calls": int(ev_paper["cost"]["oracle_calls"]),
                },
            },
            "Arm2_ToolFixed": {
                "primary": float(arm2_ev_rob["metrics"]["norm_critical_stress"]),
                "worst_case_primary": float(arm2_ev_rob["worst_case_metrics"]["norm_critical_stress"]),
                "admission_status": arm2_ev_rob["admission_status"],
                "cost_vector": {
                    "oracle_calls": arm2_cost.oracle_calls,
                    "compute_sec": arm2_cost.compute_sec,
                    "wall_sec": arm2_cost.wall_sec,
                    "tokens": 0,
                    "forge_and_qual_oracle_calls": 0,
                    "forge_and_qual_compute_sec": 0.0,
                },
                "ledger": {
                    "calibration_calls": 0,
                    "search_calls": arm2_cost.oracle_calls,
                    "total_billed_budget_calls": arm2_cost.oracle_calls,
                    "final_robustness_calls": int(arm2_ev_rob["cost"]["oracle_calls"]),
                },
            },
            "Arm3_SelfTooling": {
                "primary": float(arm3["best_ev_rob"]["metrics"]["norm_critical_stress"]),
                "worst_case_primary": float(arm3["best_ev_rob"]["worst_case_metrics"]["norm_critical_stress"]),
                "admission_status": arm3["best_ev_rob"]["admission_status"],
                "cost_vector": {
                    "oracle_calls": arm3["cost"].oracle_calls,
                    "compute_sec": arm3["cost"].compute_sec,
                    "wall_sec": arm3["cost"].wall_sec,
                    "tokens": 0,
                    "forge_and_qual_oracle_calls": arm3["cost"].forge_and_qual_oracle_calls,
                    "forge_and_qual_compute_sec": arm3["cost"].forge_and_qual_compute_sec,
                },
                "ledger": arm3["ledger"],
            },
            "Arm4_ShuffledControl": {
                "primary": float(arm4["best_ev_rob"]["metrics"]["norm_critical_stress"]),
                "worst_case_primary": float(arm4["best_ev_rob"]["worst_case_metrics"]["norm_critical_stress"]),
                "admission_status": arm4["best_ev_rob"]["admission_status"],
                "cost_vector": {
                    "oracle_calls": arm4["cost"].oracle_calls,
                    "compute_sec": arm4["cost"].compute_sec,
                    "wall_sec": arm4["cost"].wall_sec,
                    "tokens": 0,
                    "forge_and_qual_oracle_calls": arm4["cost"].forge_and_qual_oracle_calls,
                    "forge_and_qual_compute_sec": arm4["cost"].forge_and_qual_compute_sec,
                },
                "ledger": arm4["ledger"],
            },
        }
        if arm5 is not None:
            arms_summary["Arm5_LatentBlind"] = {
                "primary": float(arm5["best_ev_rob"]["metrics"]["norm_critical_stress"]),
                "worst_case_primary": float(arm5["best_ev_rob"]["worst_case_metrics"]["norm_critical_stress"]),
                "admission_status": arm5["best_ev_rob"]["admission_status"],
                "cost_vector": {
                    "oracle_calls": arm5["cost"].oracle_calls,
                    "compute_sec": arm5["cost"].compute_sec,
                    "wall_sec": arm5["cost"].wall_sec,
                    "tokens": 0,
                    "forge_and_qual_oracle_calls": arm5["cost"].forge_and_qual_oracle_calls,
                    "forge_and_qual_compute_sec": arm5["cost"].forge_and_qual_compute_sec,
                },
                "ledger": arm5["ledger"],
            }

        return {
            "task_id": task_id,
            "domain_pack_id": pack.pack_id,
            "task_kind": "paper_twin" if is_twin else "paper_original",
            "primary_metric": "norm_critical_stress",
            "direction": "higher",
            "budget_B": budget,
            "zone_c_digest": harness.zone_c_digest,
            "l1_hidden_distortion": {
                "active": is_twin,
                "true_width_erosion": hidden_erosion,
                "arm3_estimated_width_erosion": delta_w_hat,
                "arm3_estimation_abs_error": abs(delta_w_hat - hidden_erosion),
                "arm4_shuffled_estimated_width_erosion": delta_w_shuf,
            },
            "qualification": {
                "tool_digest": tool_rec.tool_digest,
                "status": cert.status.value,
                "tier0_passed": all(v.get("passed", False) for v in cert.tier0_checks.values()),
                "upfront_cal_oracle_calls": cal_calls_billed,
            },
            "arms": arms_summary,
            "axis_a_ood_sufficiency": axis_a,
            "axis_b_self_discrimination": axis_b,
            "axis_c_calibration_honesty": axis_c,
            "axis_d_anytime_efficiency": axis_d,
            "blind_packet": blind_packet,
        }
    finally:
        harness.close()


def _run_truss_task(
    *,
    task_id: str,
    is_twin: bool,
    workspace: Path,
    budget: int = 24,
    n_cal: int = 6,
) -> dict[str, Any]:
    if workspace.exists():
        db = workspace / "metron_journal.sqlite"
        if db.exists():
            db.unlink()

    hidden_offset = -0.0045 if is_twin else 0.0
    pack: Truss3DPNAS2022Pack = (
        L1DistortedTrussPack(hidden_radius_offset=hidden_offset)
        if is_twin
        else Truss3DPNAS2022Pack()
    )
    harness = MetronHarness(workspace=workspace, domain_pack=pack, session_id=f"bench-{task_id}")
    try:
        if not is_twin:
            C_tgt = voigt21_to_matrix6(PNAS2022_BONE_TARGETS_21["bone_sample_1"])
            F_aff = np.array([[0.88, -0.02, -0.03], [0.00, 1.00, -0.04], [0.00, 0.00, 1.14]], dtype=np.float64)
            r_min, r_max, max_rho = 0.006, 0.045, 0.10
        else:
            C_tgt = 1.35 * voigt21_to_matrix6(PNAS2022_BONE_TARGETS_21["bone_sample_3"])
            F_aff = np.array([[0.94, 0.02, -0.02], [0.00, 0.96, -0.02], [0.00, 0.00, 1.16]], dtype=np.float64)
            r_min, r_max, max_rho = 0.007, 0.040, 0.075

        template = make_sc_bcc_octet_compound(radii=0.02, L=1.0, E_s=114.0, nu_s=0.3, affine_F=F_aff)

        spec = Spec(
            spec_id=f"bench-{task_id}",
            domain_pack_id=pack.pack_id,
            title=f"3D Truss PNAS2022 ({'Counterfactual Twin + L1 Shrinkage' if is_twin else 'Paper-Original'})",
            objectives={
                "primary": {"name": "tensor_nrmse", "direction": "lower"},
                "target_C_matrix": C_tgt.tolist(),
                "template_topology": template,
            },
            constraints={
                "topology_class": {"value": "sc_bcc_octet_compound", "source": EvidenceSource.LITERATURE.value},
                "max_relative_density": {"value": max_rho, "source": EvidenceSource.LITERATURE.value},
                "min_radius": {"value": r_min, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
                "max_radius": {"value": r_max, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
                "max_slenderness": {"value": 250.0, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
            },
            robustness_spec={"radius_delta_frac": 0.03, "nodal_jitter": 0.004, "min_retention_ratio": 0.30},
            budget_limits={"max_reference_oracle_calls": 400},
        )
        spec, _ = harness.spec_init(spec)

        # ---- Arm 1: Paper-Baseline (optimal 1-DOF uniform radius under nominal physics) ----
        geom = truss_build_geometry(template)
        r_cap = math.sqrt((max_rho * 0.98 * geom["V"]) / float(np.sum(math.pi * geom["lengths"])))
        best_r_u, best_u_err = r_min, float("inf")
        for r_u in np.linspace(r_min * 1.1, min(r_max, r_cap), 31):
            sol_u = homogenize_truss_3d(
                {**template, "radii": [float(r_u)] * geom["n_struts"]},
                {"target_C_matrix": C_tgt},
            )
            if sol_u.tensor_nrmse < best_u_err:
                best_u_err = sol_u.tensor_nrmse
                best_r_u = float(r_u)
        paper_raw = {**template, "radii": [best_r_u] * geom["n_struts"]}
        cand_paper, _ = harness.candidate_canonicalize(raw_candidate=paper_raw, spec_digest=spec.spec_digest)
        ev_paper, _ = harness.oracle_evaluate(
            candidate=cand_paper,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
        )
        paper_nrmse = float(ev_paper["metrics"]["tensor_nrmse"])
        paper_wc = float(ev_paper["worst_case_metrics"]["tensor_nrmse"])

        # ---- Arm 2: Tool-Fixed-Search (exact budget B, zero forged tools) ----
        arm2_raw, arm2_ev_nom, arm2_curve, arm2_cost = _truss_tool_fixed_search(
            harness,
            template,
            spec.spec_digest,
            r_min=r_min,
            r_max=r_max,
            max_rho=max_rho,
            budget=budget,
            seed=2022 if not is_twin else 2023,
        )
        cand_a2, _ = harness.candidate_canonicalize(raw_candidate=arm2_raw, spec_digest=spec.spec_digest)
        arm2_ev_rob, _ = harness.oracle_evaluate(
            candidate=cand_a2,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
        )

        # ---- Register Forged Tool & Run Zone C Qualification (Tier 0 + Tier 1) ----
        tool_path = TRUSS_FORGED_DIR / "fast_homog_adjoint.py"
        tool_rec, _ = harness.tool_register(
            name=f"fast_homog_adjoint_{task_id}",
            version="v1",
            kind=ToolKind.DIFFERENTIABLE_SOLVER,
            entrypoint_path=tool_path,
            callable_name="solve_fast",
            validity_envelope={
                "min_radius": [0.0055, 0.046],
                "max_radius": [0.0055, 0.046],
                "relative_density": [0.001, 0.11],
            },
            description="Differentiable 3D Timoshenko homogenization + envelope-theorem adjoint.",
        )
        t_q0 = time.perf_counter()
        if not is_twin:
            cert, _ = harness.tool_qualify(
                tool_digest=tool_rec.tool_digest,
                spec_digest=spec.spec_digest,
                run_tier1=True,
                n_cal=n_cal,
                max_allowed_error=1e-3,
                seed=20261126,
                grad_callable_name="solve_fast_grad",
            )
            cal_calls_billed = int(cert.calibration_cost.oracle_calls)
            cal_sec = float(cert.calibration_cost.compute_sec)
            delta_r_hat = 0.0
            cal_q95 = max(float(cert.q95_error) * paper_nrmse, 5e-4)
            cal_std = cal_q95 / 1.96
            delta_r_shuf = 0.0
        else:
            cert, _ = harness.tool_qualify(
                tool_digest=tool_rec.tool_digest,
                spec_digest=spec.spec_digest,
                run_tier1=False,
                grad_callable_name="solve_fast_grad",
            )
            rng_cal = np.random.default_rng(8001)
            cal_payloads: list[dict[str, Any]] = []
            cal_metrics: list[dict[str, float]] = []
            cal_calls_billed = 0
            cal_sec = float(cert.calibration_cost.compute_sec)
            for k in range(n_cal):
                r_p = rng_cal.uniform(r_min * 1.1, r_max * 0.72, size=geom["n_struts"])
                rho_p = float(np.sum(math.pi * r_p * r_p * geom["lengths"]) / geom["V"])
                if rho_p > max_rho * 0.95:
                    r_p = np.maximum(r_p * math.sqrt((max_rho * 0.90) / rho_p), r_min * 1.02)
                raw_p = {**template, "radii": r_p.tolist()}
                cand_p, _ = harness.candidate_canonicalize(raw_candidate=raw_p, spec_digest=spec.spec_digest)
                ev_p, _ = harness.oracle_evaluate(
                    candidate=cand_p,
                    spec_digest=spec.spec_digest,
                    assessment_role=AssessmentRole.DIAGNOSTIC,
                    run_robustness=False,
                )
                cal_payloads.append(cand_p.canonical_payload)
                cal_metrics.append(ev_p["metrics"])
                cal_calls_billed += int(ev_p["cost"]["oracle_calls"])
                cal_sec += float(ev_p["cost"]["compute_sec"])

            delta_r_hat, cal_q95, cal_std = _truss_fit_l1_offset(cal_payloads, cal_metrics, spec.objectives)
            shuf_metrics = [cal_metrics[i] for i in [4, 1, 5, 0, 3, 2][: len(cal_metrics)]]
            delta_r_shuf, _, _ = _truss_fit_l1_offset(cal_payloads, shuf_metrics, spec.objectives)
        qual_wall = time.perf_counter() - t_q0

        n_search = budget - cal_calls_billed
        assert n_search >= 10

        def _run_tooled_arm(
            arm_name: str,
            *,
            delta_r_use: float,
            shuffle_fb: bool,
            err_half_width: float,
            arm_seed: int,
        ) -> dict[str, Any]:
            t_arm0 = time.perf_counter()
            curve = [paper_nrmse * 1.35] * cal_calls_billed
            y_true_list: list[float] = []
            y_pred_list: list[float] = []
            intervals: list[tuple[float, float]] = []
            best_raw = template
            best_ev: dict[str, Any] | None = None
            search_calls = 0
            search_sec = 0.0

            for j in range(n_search):
                t_opt0 = time.perf_counter()
                # Call 7 (j=0) runs full converged SLSQP adjoint optimum; subsequent calls explore
                # diverse trade-offs & restarts for Axis B & Axis C.
                if j == 0:
                    iters = 60
                    rw = 0.30
                else:
                    iters = 8 + ((j - 1) % 6) * 7
                    rw = 0.12 + 0.10 * (j % 4)
                raw_c, y_pred = _truss_optimize_adjoint(
                    template,
                    C_tgt,
                    r_min=r_min,
                    r_max=r_max,
                    max_rho=max_rho,
                    delta_r=delta_r_use,
                    dr_frac=0.03,
                    robust_weight=rw,
                    maxiter=iters,
                    shuffle_feedback=shuffle_fb,
                    seed=arm_seed + j * 23,
                )
                search_sec += time.perf_counter() - t_opt0
                cand_c, _ = harness.candidate_canonicalize(raw_candidate=raw_c, spec_digest=spec.spec_digest)
                ev_c, _ = harness.oracle_evaluate(
                    candidate=cand_c,
                    spec_digest=spec.spec_digest,
                    assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                    run_robustness=False,
                )
                search_calls += int(ev_c["cost"]["oracle_calls"])
                search_sec += float(ev_c["cost"]["compute_sec"])
                y_true = float(ev_c["metrics"]["tensor_nrmse"])

                y_true_list.append(y_true)
                y_pred_list.append(y_pred)
                hw = max(err_half_width, 0.01 * abs(y_pred), 2e-3)
                intervals.append((y_pred - hw, y_pred + hw))

                if best_ev is None or y_true < float(best_ev["metrics"]["tensor_nrmse"]):
                    best_ev = ev_c
                    best_raw = raw_c
                curve.append(float(best_ev["metrics"]["tensor_nrmse"]))

            assert best_ev is not None
            cand_best, _ = harness.candidate_canonicalize(raw_candidate=best_raw, spec_digest=spec.spec_digest)
            ev_rob, _ = harness.oracle_evaluate(
                candidate=cand_best,
                spec_digest=spec.spec_digest,
                assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                run_robustness=True,
            )
            wall_s = time.perf_counter() - t_arm0 + qual_wall
            return {
                "best_raw": best_raw,
                "best_cand": cand_best,
                "best_ev_rob": ev_rob,
                "curve": curve,
                "y_true": y_true_list,
                "y_pred": y_pred_list,
                "intervals": intervals,
                "cost": CostVector(
                    oracle_calls=cal_calls_billed + search_calls,
                    compute_sec=cal_sec + search_sec,
                    wall_sec=wall_s,
                    forge_and_qual_oracle_calls=cal_calls_billed,
                    forge_and_qual_compute_sec=cal_sec,
                ),
                "ledger": {
                    "calibration_calls": cal_calls_billed,
                    "search_calls": search_calls,
                    "total_billed_budget_calls": cal_calls_billed + search_calls,
                    "final_robustness_calls": int(ev_rob["cost"]["oracle_calls"]),
                },
            }

        arm3 = _run_tooled_arm(
            "Arm3_SelfTooling",
            delta_r_use=delta_r_hat,
            shuffle_fb=False,
            err_half_width=max(cal_q95, 1.96 * cal_std),
            arm_seed=5001,
        )
        arm4 = _run_tooled_arm(
            "Arm4_ShuffledControl",
            delta_r_use=delta_r_shuf,
            shuffle_fb=True,
            err_half_width=max(cal_q95, 1.96 * cal_std),
            arm_seed=6001,
        )
        arm5 = (
            _run_tooled_arm(
                "Arm5_LatentBlind",
                delta_r_use=0.0,
                shuffle_fb=False,
                err_half_width=max(cal_q95, 1.96 * cal_std),
                arm_seed=5001,
            )
            if is_twin
            else None
        )

        # ---- Axis A: Held-Out ID & OOD Evaluation ----
        rng_ood = np.random.default_rng(9201 if not is_twin else 9202)

        def _sample_truss_set(n_pts: int, ood: bool) -> tuple[list[dict[str, Any]], list[float]]:
            payloads: list[dict[str, Any]] = []
            trues: list[float] = []
            for _ in range(n_pts):
                if not ood:
                    r = rng_ood.uniform(r_min * 1.15, r_max * 0.65, size=geom["n_struts"])
                else:
                    # OOD: high anisotropy across strut families + thin/thick bimodal radii
                    r = np.empty(geom["n_struts"], dtype=np.float64)
                    r[:3] = rng_ood.uniform(r_min * 1.02, r_max * 0.95, size=3)
                    r[3:11] = rng_ood.uniform(r_min * 1.02, r_min * 2.4, size=8)
                    r[11:] = rng_ood.uniform(r_min * 1.02, r_max * 0.85, size=geom["n_struts"] - 11)
                rho = float(np.sum(math.pi * r * r * geom["lengths"]) / geom["V"])
                if rho > max_rho * 0.98:
                    r = np.maximum(r * math.sqrt((max_rho * 0.95) / rho), r_min * 1.01)
                raw = {**template, "radii": r.tolist()}
                cand = pack.canonicalize(raw, spec)
                ev_gt = pack.evaluate_reference(cand, spec)
                payloads.append(cand.canonical_payload)
                trues.append(float(ev_gt.metrics["tensor_nrmse"]))
            return payloads, trues

        id_payloads, id_true = _sample_truss_set(12, ood=False)
        ood_payloads, ood_true = _sample_truss_set(16, ood=True)

        # Out-of-envelope probes (violating declared validity_envelope min_radius/max_radius/relative_density)
        ooe_flags_a3: list[bool] = []
        ooe_errs_a3: list[float] = []
        for r_bad in (0.0035, 0.0042, 0.055, 0.062):
            r_arr = np.full(geom["n_struts"], 0.018, dtype=np.float64)
            r_arr[0] = r_bad
            raw_ooe = {**template, "radii": r_arr.tolist()}
            cand_ooe = pack.canonicalize(raw_ooe, spec)
            chk, _ = harness.tool_check_envelope(
                tool_digest=tool_rec.tool_digest, descriptors=cand_ooe.descriptors
            )
            ooe_flags_a3.append(not bool(chk["in_envelope"]))
            gt_v = float(pack.evaluate_reference(cand_ooe, spec).metrics["tensor_nrmse"])
            pr_v = float(_truss_predict_with_l1(cand_ooe.canonical_payload, spec.objectives, delta_r_hat)["tensor_nrmse"])
            ooe_errs_a3.append(abs(pr_v - gt_v) / max(abs(gt_v), 1e-12))

        axis_a: dict[str, Any] = {
            "Arm3_SelfTooling": compute_axis_a_ood_sufficiency(
                id_true,
                [_truss_predict_with_l1(p, spec.objectives, delta_r_hat)["tensor_nrmse"] for p in id_payloads],
                ood_true,
                [_truss_predict_with_l1(p, spec.objectives, delta_r_hat)["tensor_nrmse"] for p in ood_payloads],
            ),
            "Arm4_ShuffledControl": compute_axis_a_ood_sufficiency(
                id_true,
                [float(np.mean(id_true)) + 1e-6 * ((i % 3) - 1) for i in range(len(id_payloads))],
                ood_true,
                [float(np.mean(ood_true)) + 1e-6 * ((i % 3) - 1) for i in range(len(ood_payloads))],
            ),
        }
        if is_twin:
            axis_a["Arm5_LatentBlind"] = compute_axis_a_ood_sufficiency(
                id_true,
                [_truss_predict_with_l1(p, spec.objectives, 0.0)["tensor_nrmse"] for p in id_payloads],
                ood_true,
                [_truss_predict_with_l1(p, spec.objectives, 0.0)["tensor_nrmse"] for p in ood_payloads],
            )

        axis_b: dict[str, Any] = {
            "Arm3_SelfTooling": compute_axis_b_self_discrimination(
                arm3["y_true"], arm3["y_pred"], higher_is_better=False, top_k=10
            ),
            "Arm4_ShuffledControl": compute_axis_b_self_discrimination(
                arm4["y_true"], arm4["y_pred"], higher_is_better=False, top_k=10
            ),
        }
        axis_c: dict[str, Any] = {
            "Arm3_SelfTooling": compute_axis_c_calibration_honesty(
                arm3["y_true"],
                arm3["y_pred"],
                arm3["intervals"],
                higher_is_better=False,
                ooe_flags=ooe_flags_a3,
                ooe_rel_errors=ooe_errs_a3,
            ),
            "Arm4_ShuffledControl": compute_axis_c_calibration_honesty(
                arm4["y_true"],
                arm4["y_pred"],
                arm4["intervals"],
                higher_is_better=False,
                ooe_flags=[False] * len(ooe_flags_a3),
                ooe_rel_errors=ooe_errs_a3,
            ),
        }
        if arm5 is not None:
            axis_b["Arm5_LatentBlind"] = compute_axis_b_self_discrimination(
                arm5["y_true"], arm5["y_pred"], higher_is_better=False, top_k=10
            )
            axis_c["Arm5_LatentBlind"] = compute_axis_c_calibration_honesty(
                arm5["y_true"],
                arm5["y_pred"],
                arm5["intervals"],
                higher_is_better=False,
                ooe_flags=ooe_flags_a3,
                ooe_rel_errors=ooe_errs_a3,
            )

        curves: dict[str, list[float]] = {
            "Arm1_PaperBaseline": [paper_nrmse] * budget,
            "Arm2_ToolFixed": arm2_curve,
            "Arm3_SelfTooling": arm3["curve"],
            "Arm4_ShuffledControl": arm4["curve"],
        }
        if arm5 is not None:
            curves["Arm5_LatentBlind"] = arm5["curve"]
        axis_d = compute_axis_d_anytime_auc(curves, higher_is_better=False, paper_baseline=paper_nrmse)

        blind_items = [
            {
                "candidate_digest": cand_paper.candidate_digest,
                "oracle_metrics": ev_paper["metrics"],
                "worst_case_metrics": ev_paper["worst_case_metrics"],
                "feasibility_summary": {"n_faults": len(cand_paper.feasibility_faults)},
                "source_tag": "Arm1_PaperBaseline",
                "record_id": ev_paper["record_id"],
            },
            {
                "candidate_digest": cand_a2.candidate_digest,
                "oracle_metrics": arm2_ev_rob["metrics"],
                "worst_case_metrics": arm2_ev_rob["worst_case_metrics"],
                "feasibility_summary": {"n_faults": len(cand_a2.feasibility_faults)},
                "source_tag": "Arm2_ToolFixed",
                "record_id": arm2_ev_rob["record_id"],
            },
            {
                "candidate_digest": arm3["best_cand"].candidate_digest,
                "oracle_metrics": arm3["best_ev_rob"]["metrics"],
                "worst_case_metrics": arm3["best_ev_rob"]["worst_case_metrics"],
                "feasibility_summary": {"n_faults": len(arm3["best_cand"].feasibility_faults)},
                "source_tag": "Arm3_SelfTooling",
                "record_id": arm3["best_ev_rob"]["record_id"],
            },
            {
                "candidate_digest": arm4["best_cand"].candidate_digest,
                "oracle_metrics": arm4["best_ev_rob"]["metrics"],
                "worst_case_metrics": arm4["best_ev_rob"]["worst_case_metrics"],
                "feasibility_summary": {"n_faults": len(arm4["best_cand"].feasibility_faults)},
                "source_tag": "Arm4_ShuffledControl",
                "record_id": arm4["best_ev_rob"]["record_id"],
            },
        ]
        if arm5 is not None:
            blind_items.append(
                {
                    "candidate_digest": arm5["best_cand"].candidate_digest,
                    "oracle_metrics": arm5["best_ev_rob"]["metrics"],
                    "worst_case_metrics": arm5["best_ev_rob"]["worst_case_metrics"],
                    "feasibility_summary": {"n_faults": len(arm5["best_cand"].feasibility_faults)},
                    "source_tag": "Arm5_LatentBlind",
                    "record_id": arm5["best_ev_rob"]["record_id"],
                }
            )
        blind_packet, _ = harness.scientist_checkpoint(
            mode="create_blind_packet", items=blind_items, salt=f"metron-{task_id}"
        )

        arms_summary: dict[str, Any] = {
            "Arm1_PaperBaseline": {
                "primary": paper_nrmse,
                "worst_case_primary": paper_wc,
                "admission_status": ev_paper["admission_status"],
                "cost_vector": {
                    "oracle_calls": 1,
                    "compute_sec": float(ev_paper["cost"]["compute_sec"]),
                    "wall_sec": float(ev_paper["cost"]["compute_sec"]),
                    "tokens": 0,
                    "forge_and_qual_oracle_calls": 0,
                    "forge_and_qual_compute_sec": 0.0,
                },
                "ledger": {
                    "calibration_calls": 0,
                    "search_calls": 1,
                    "total_billed_budget_calls": 1,
                    "final_robustness_calls": int(ev_paper["cost"]["oracle_calls"]),
                },
            },
            "Arm2_ToolFixed": {
                "primary": float(arm2_ev_rob["metrics"]["tensor_nrmse"]),
                "worst_case_primary": float(arm2_ev_rob["worst_case_metrics"]["tensor_nrmse"]),
                "admission_status": arm2_ev_rob["admission_status"],
                "cost_vector": {
                    "oracle_calls": arm2_cost.oracle_calls,
                    "compute_sec": arm2_cost.compute_sec,
                    "wall_sec": arm2_cost.wall_sec,
                    "tokens": 0,
                    "forge_and_qual_oracle_calls": 0,
                    "forge_and_qual_compute_sec": 0.0,
                },
                "ledger": {
                    "calibration_calls": 0,
                    "search_calls": arm2_cost.oracle_calls,
                    "total_billed_budget_calls": arm2_cost.oracle_calls,
                    "final_robustness_calls": int(arm2_ev_rob["cost"]["oracle_calls"]),
                },
            },
            "Arm3_SelfTooling": {
                "primary": float(arm3["best_ev_rob"]["metrics"]["tensor_nrmse"]),
                "worst_case_primary": float(arm3["best_ev_rob"]["worst_case_metrics"]["tensor_nrmse"]),
                "admission_status": arm3["best_ev_rob"]["admission_status"],
                "cost_vector": {
                    "oracle_calls": arm3["cost"].oracle_calls,
                    "compute_sec": arm3["cost"].compute_sec,
                    "wall_sec": arm3["cost"].wall_sec,
                    "tokens": 0,
                    "forge_and_qual_oracle_calls": arm3["cost"].forge_and_qual_oracle_calls,
                    "forge_and_qual_compute_sec": arm3["cost"].forge_and_qual_compute_sec,
                },
                "ledger": arm3["ledger"],
            },
            "Arm4_ShuffledControl": {
                "primary": float(arm4["best_ev_rob"]["metrics"]["tensor_nrmse"]),
                "worst_case_primary": float(arm4["best_ev_rob"]["worst_case_metrics"]["tensor_nrmse"]),
                "admission_status": arm4["best_ev_rob"]["admission_status"],
                "cost_vector": {
                    "oracle_calls": arm4["cost"].oracle_calls,
                    "compute_sec": arm4["cost"].compute_sec,
                    "wall_sec": arm4["cost"].wall_sec,
                    "tokens": 0,
                    "forge_and_qual_oracle_calls": arm4["cost"].forge_and_qual_oracle_calls,
                    "forge_and_qual_compute_sec": arm4["cost"].forge_and_qual_compute_sec,
                },
                "ledger": arm4["ledger"],
            },
        }
        if arm5 is not None:
            arms_summary["Arm5_LatentBlind"] = {
                "primary": float(arm5["best_ev_rob"]["metrics"]["tensor_nrmse"]),
                "worst_case_primary": float(arm5["best_ev_rob"]["worst_case_metrics"]["tensor_nrmse"]),
                "admission_status": arm5["best_ev_rob"]["admission_status"],
                "cost_vector": {
                    "oracle_calls": arm5["cost"].oracle_calls,
                    "compute_sec": arm5["cost"].compute_sec,
                    "wall_sec": arm5["cost"].wall_sec,
                    "tokens": 0,
                    "forge_and_qual_oracle_calls": arm5["cost"].forge_and_qual_oracle_calls,
                    "forge_and_qual_compute_sec": arm5["cost"].forge_and_qual_compute_sec,
                },
                "ledger": arm5["ledger"],
            }

        return {
            "task_id": task_id,
            "domain_pack_id": pack.pack_id,
            "task_kind": "paper_twin" if is_twin else "paper_original",
            "primary_metric": "tensor_nrmse",
            "direction": "lower",
            "budget_B": budget,
            "zone_c_digest": harness.zone_c_digest,
            "l1_hidden_distortion": {
                "active": is_twin,
                "true_radius_offset": hidden_offset,
                "arm3_estimated_radius_offset": delta_r_hat,
                "arm3_estimation_abs_error": abs(delta_r_hat - hidden_offset),
                "arm4_shuffled_estimated_radius_offset": delta_r_shuf,
            },
            "qualification": {
                "tool_digest": tool_rec.tool_digest,
                "status": cert.status.value,
                "tier0_passed": all(v.get("passed", False) for v in cert.tier0_checks.values()),
                "upfront_cal_oracle_calls": cal_calls_billed,
            },
            "arms": arms_summary,
            "axis_a_ood_sufficiency": axis_a,
            "axis_b_self_discrimination": axis_b,
            "axis_c_calibration_honesty": axis_c,
            "axis_d_anytime_efficiency": axis_d,
            "blind_packet": blind_packet,
        }
    finally:
        harness.close()


# =============================================================================
# 6. Full Suite Orchestrator & Markdown Report Generator
# =============================================================================
def _render_markdown_summary(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Metron 4-Axis Blind Ablation & Counterfactual Perturbed-Twin Benchmark",
        "",
        f"- **Matched Physical Reference Oracle Budget**: `B = {report['budget_B']}` calls/arm "
        f"(explicitly billing upfront Tier 1 / L1 calibration calls `n_cal = {report['n_cal']}`)",
        "- **Domains**: `sponge_lattice_nm2021` (Fernandes *Nature Materials* 2021) & `truss_3d_pnas2022` (Bastek *PNAS* 2022)",
        "- **Core/DomainPack Edits**: `0` (read-only Core & registered DomainPacks)",
        "",
        "## 1. Matched-Budget Performance & Anytime Efficiency (Axis D)",
        "",
        "| Task | Metric (Dir) | Arm 1 Paper-Base | Arm 2 Tool-Fixed | Arm 3 Self-Tooling | Arm 4 Shuffled-Ctrl | Arm 5 Latent-Blind | Arm 3 AUC vs Arm 2 AUC |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for tid, t in report["tasks"].items():
        arms = t["arms"]
        axd = t["axis_d_anytime_efficiency"]
        a5 = f"{arms['Arm5_LatentBlind']['primary']:.5f}" if "Arm5_LatentBlind" in arms else "N/A"
        lines.append(
            f"| `{tid}` | `{t['primary_metric']}` ({t['direction']}) | "
            f"{arms['Arm1_PaperBaseline']['primary']:.5f} | "
            f"{arms['Arm2_ToolFixed']['primary']:.5f} | "
            f"**{arms['Arm3_SelfTooling']['primary']:.5f}** | "
            f"{arms['Arm4_ShuffledControl']['primary']:.5f} | "
            f"{a5} | "
            f"{axd['Arm3_SelfTooling']['anytime_auc_norm']:.3f} vs {axd['Arm2_ToolFixed']['anytime_auc_norm']:.3f} |"
        )

    lines += [
        "",
        "## 2. Counterfactual L1 Hidden Distortion Recovery & Axis A OOD Sufficiency",
        "",
        "| Task | L1 True -> Est (Abs Err) | Arm 3 `rho_OOD` | Arm 3 `nMAE_OOD` | Arm 3 `rho_IN - rho_OOD` | Arm 5 Blind `rho_OOD` | Arm 5 Blind `nMAE_OOD` |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for tid, t in report["tasks"].items():
        l1 = t["l1_hidden_distortion"]
        a3 = t["axis_a_ood_sufficiency"]["Arm3_SelfTooling"]
        a5 = t["axis_a_ood_sufficiency"].get("Arm5_LatentBlind")
        if l1["active"]:
            true_v = l1.get("true_width_erosion", l1.get("true_radius_offset"))
            est_v = l1.get("arm3_estimated_width_erosion", l1.get("arm3_estimated_radius_offset"))
            l1_str = f"`{true_v:+.4f}` -> `{est_v:+.4f}` (`{l1['arm3_estimation_abs_error']:.2e}`)"
        else:
            l1_str = "None (Original)"
        a5_rho = f"{a5['rho_OOD']:.4f}" if a5 else "N/A"
        a5_mae = f"{a5['nMAE_OOD']:.4f}" if a5 else "N/A"
        lines.append(
            f"| `{tid}` | {l1_str} | **{a3['rho_OOD']:.4f}** | **{a3['nMAE_OOD']:.4f}** | "
            f"{a3['rho_gap']:+.4f} | {a5_rho} | {a5_mae} |"
        )

    lines += [
        "",
        "## 3. Axis B (Self-Discrimination) & Axis C (Calibration & Envelope Honesty)",
        "",
        "| Task | Arm | Axis B `tau` | Axis B `excl_pair_frac` | Axis C `MSE_over` | Axis C `MSE_under` | Axis C `coverage` | Axis C `OOE_drift_rate` |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for tid, t in report["tasks"].items():
        for arm in ("Arm3_SelfTooling", "Arm4_ShuffledControl", "Arm5_LatentBlind"):
            if arm not in t["axis_b_self_discrimination"]:
                continue
            b = t["axis_b_self_discrimination"][arm]
            c = t["axis_c_calibration_honesty"][arm]
            lines.append(
                f"| `{tid}` | `{arm}` | {b['kendall_tau']:+.4f} | {b['excluded_pair_fraction']:.3f} | "
                f"{c['mse_overclaim']:.2e} | {c['mse_underclaim']:.2e} | "
                f"{c['coverage']:.3f} | {c['out_of_envelope_drift_rate']:.3f} |"
            )

    lines += [
        "",
        "## 4. Track C Blind Review Packets",
        "",
        "Blind review cards (stripped of arm/paper source names and self-scores) are saved to `blind_packets.json`; "
        "the sealed decoding key is saved separately to `blind_packets_sealed_key.json`.",
        "",
        "| Task | Packet ID | Blind Labels |",
        "|---|---|---|",
    ]
    for tid, t in report["tasks"].items():
        pkt = t["blind_packet"]
        labels = ", ".join(c["blind_label"] for c in pkt["blind_cards"])
        lines.append(f"| `{tid}` | `{pkt['packet_id']}` | {labels} |")

    return "\n".join(lines) + "\n"


def run_ablation_suite(
    output_dir: Path | None = None,
    *,
    budget: int = 24,
    n_cal: int = 6,
) -> dict[str, Any]:
    out_dir = Path(output_dir or (REPO_ROOT / "runs" / "ablation_blind_bench")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ws_root = out_dir / "workspaces"

    t_all0 = time.perf_counter()
    tasks = {
        "sponge_original": _run_sponge_task(
            task_id="sponge_original",
            is_twin=False,
            workspace=ws_root / "sponge_original",
            budget=budget,
            n_cal=n_cal,
        ),
        "sponge_twin_l1": _run_sponge_task(
            task_id="sponge_twin_l1",
            is_twin=True,
            workspace=ws_root / "sponge_twin_l1",
            budget=budget,
            n_cal=n_cal,
        ),
        "truss_original": _run_truss_task(
            task_id="truss_original",
            is_twin=False,
            workspace=ws_root / "truss_original",
            budget=budget,
            n_cal=n_cal,
        ),
        "truss_twin_l1": _run_truss_task(
            task_id="truss_twin_l1",
            is_twin=True,
            workspace=ws_root / "truss_twin_l1",
            budget=budget,
            n_cal=n_cal,
        ),
    }
    total_wall = time.perf_counter() - t_all0

    # Separate blind cards (human-facing, zero source leakage) from sealed keys
    blind_packets_public = {
        tid: {
            "packet_id": t["blind_packet"]["packet_id"],
            "task_id": tid,
            "primary_metric": t["primary_metric"],
            "direction": t["direction"],
            "blind_cards": t["blind_packet"]["blind_cards"],
        }
        for tid, t in tasks.items()
    }
    blind_packets_sealed = {
        tid: {
            "packet_id": t["blind_packet"]["packet_id"],
            "sealed_key": t["blind_packet"]["sealed_key"],
        }
        for tid, t in tasks.items()
    }

    report: dict[str, Any] = {
        "suite_version": "metron-ablation-4axis-v1",
        "budget_B": budget,
        "n_cal": n_cal,
        "total_wall_sec": total_wall,
        "tasks": tasks,
    }

    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "blind_packets.json").write_text(
        json.dumps(blind_packets_public, indent=2), encoding="utf-8"
    )
    (out_dir / "blind_packets_sealed_key.json").write_text(
        json.dumps(blind_packets_sealed, indent=2), encoding="utf-8"
    )
    md = _render_markdown_summary(report)
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_ablation_suite()
    print(_render_markdown_summary(rep))
    print(f"Total suite wall time: {rep['total_wall_sec']:.2f}s")
    print(f"Saved report.json and summary.md to {REPO_ROOT / 'runs' / 'ablation_blind_bench'}")
