"""Metron v0.7.0 Verification Suite: Native Stochastic Metrology & Active Multi-Fidelity Residual Feed.

Proves all 6 Part-1 verification gates with an inline synthetic noisy/multi-fidelity DomainPack
(zero edits to production domain packs):
1. Replicate-aware stochastic `eval_cache`, honest `n_replicates` billing, unbiased stderr,
   robustness `worst_case_stderr`, deterministic backward-compatibility, and hard budget gate.
2. Statistical significance (`z * combined_stderr`) in `check_beat_the_paper` + sealed anchor stderr.
3. Loud P1 rejection of negative / NaN / non-finite `metric_stderr` and `oracle_reproduced_stderr`.
4. Statistical significance blocking of noise-masked quality-only RSI adoptions.
5. `MetronHarness.export_multifidelity_residuals` exact residual & `CORE_F06` extraction across reopens.
6. MCP `role="agent"` remains strictly 18 tools with `n_replicates` forwarded cleanly.
"""

from __future__ import annotations

import asyncio
import json
import math
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from metron.core.digest import content_digest
from metron.core.harness import MAX_ORACLE_REPLICATES, MetronHarness
from metron.core.rsi import PairedOutcome
from metron.core.scientist import PaperBaselineAnchor
from metron.core.spi import DomainPack, EnvelopeCheckResult
from metron.core.types import (
    CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
    AdmissionStatus,
    AssessmentRole,
    AuthorityAction,
    BudgetExhaustedError,
    CanonicalCandidate,
    Consequence,
    CostVector,
    EvidenceSource,
    Exactness,
    Fault,
    OracleEvaluation,
    Spec,
    Tier0Result,
    ToolKind,
)
from metron.mcp.server import build_mcp_server


def _call_mcp(server: Any, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    res = asyncio.run(server.call_tool(tool_name, arguments))
    content = res[0] if isinstance(res, tuple) else getattr(res, "content", res)
    raw = "\n".join(getattr(c, "text", str(c)) for c in content)
    return json.loads(raw)


class _SyntheticStochasticPack(DomainPack):
    """Minimal inline synthetic noisy + multi-fidelity DomainPack for v0.7 metrology tests."""

    PACK_ID = "synthetic_stochastic_v07_test"
    is_stochastic: bool = True

    def __init__(
        self,
        *,
        is_stochastic: bool = True,
        noise_schedules: dict[str, list[float]] | None = None,
        tier_overrides: dict[tuple[str, str], tuple[float, tuple[Fault, ...]]] | None = None,
    ) -> None:
        self.is_stochastic = is_stochastic
        self._noise_schedules: dict[str, list[float]] = dict(noise_schedules or {})
        self._tier_overrides: dict[tuple[str, str], tuple[float, tuple[Fault, ...]]] = dict(
            tier_overrides or {}
        )
        self._call_counts: dict[tuple[str, str], int] = {}
        self.total_oracle_invocations = 0

    @property
    def pack_id(self) -> str:
        return self.PACK_ID

    def zone_c_files(self) -> list[Path]:
        return [Path(__file__).resolve()]

    def canonicalize(self, raw_candidate: dict[str, Any], spec: Spec) -> CanonicalCandidate:
        design_id = str(raw_candidate["design_id"])
        base_score = float(raw_candidate.get("base_score", 1.0))
        sec_val = float(raw_candidate.get("secondary_metric", 1.0))
        x_val = float(raw_candidate.get("x", base_score))
        payload = {
            "design_id": design_id,
            "base_score": base_score,
            "secondary_metric": sec_val,
            "x": x_val,
        }
        digest = content_digest(payload, prefix="cand")
        return CanonicalCandidate(
            candidate_digest=digest,
            domain_pack_id=self.pack_id,
            canonical_payload=payload,
            descriptors={"x": x_val, "base_score": base_score},
            feasibility_faults=(),
        )

    def check_hard_feasibility(self, candidate: CanonicalCandidate, spec: Spec) -> list[Fault]:
        return []

    def run_tier0(
        self,
        tool_callable: Any,
        tool_kind: ToolKind,
        tool_grad_callable: Any | None = None,
        seed: int | None = None,
    ) -> Tier0Result:
        return Tier0Result(passed=True, checks={"stub": {"passed": True}})

    def evaluate_reference(
        self,
        candidate: CanonicalCandidate,
        spec: Spec,
        fidelity_tier: str = "reference",
    ) -> OracleEvaluation:
        self.total_oracle_invocations += 1
        did = str(candidate.canonical_payload["design_id"])
        base_score = float(candidate.canonical_payload["base_score"])
        sec_val = float(candidate.canonical_payload["secondary_metric"])
        faults: tuple[Fault, ...] = ()

        if (did, fidelity_tier) in self._tier_overrides:
            score, faults = self._tier_overrides[(did, fidelity_tier)]
        else:
            key = (did, fidelity_tier)
            idx = self._call_counts.get(key, 0)
            self._call_counts[key] = idx + 1
            sched = self._noise_schedules.get(did)
            if sched:
                offset = float(sched[idx % len(sched)])
            else:
                offset = 0.0
            score = base_score + offset

        return OracleEvaluation(
            candidate_digest=candidate.candidate_digest,
            spec_digest=spec.spec_digest,
            fidelity_tier=fidelity_tier,
            metrics={"score": score, "secondary_metric": sec_val},
            evidence_source=EvidenceSource.REFERENCE_ORACLE,
            postflight_faults=faults,
            cost=CostVector(oracle_calls=1, compute_sec=0.01, wall_sec=0.01),
        )

    def sample_calibration_candidates(
        self,
        validity_envelope: dict[str, Any],
        spec: Spec,
        n_points: int,
        seed: int = 20261126,
    ) -> list[CanonicalCandidate]:
        return []

    def check_envelope(
        self, descriptors: dict[str, float], validity_envelope: dict[str, Any]
    ) -> EnvelopeCheckResult:
        return EnvelopeCheckResult(in_envelope=True, violations=())

    def metric_error(
        self, tool_output: dict[str, float], reference_output: dict[str, float], spec: Spec
    ) -> tuple[float, float]:
        k = spec.objectives["primary"]["name"]
        ref = float(reference_output[k])
        signed = (float(tool_output[k]) - ref) / max(abs(ref), 1e-12)
        return abs(signed), signed

    def perturb(self, candidate: CanonicalCandidate, spec: Spec) -> list[CanonicalCandidate]:
        p = candidate.canonical_payload
        did = str(p["design_id"])
        return [
            self.canonicalize(
                {
                    "design_id": f"{did}_pert",
                    "base_score": float(p["base_score"]) * 0.95,
                    "secondary_metric": float(p["secondary_metric"]),
                    "x": float(p["x"]),
                },
                spec,
            )
        ]


def _make_spec(
    *,
    max_calls: int | None = None,
    significance_z: float | None = None,
    fidelity_agreement_tol: float = 0.15,
) -> Spec:
    primary_obj: dict[str, Any] = {"name": "score", "direction": "higher"}
    if significance_z is not None:
        primary_obj["significance_z"] = significance_z
    budget_limits: dict[str, Any] = {}
    if max_calls is not None:
        budget_limits["max_reference_oracle_calls"] = max_calls
    return Spec(
        spec_id="spec-v07-stochastic",
        domain_pack_id=_SyntheticStochasticPack.PACK_ID,
        title="Metron v0.7 Stochastic & Multi-Fidelity Verification Spec",
        objectives={
            "primary": primary_obj,
            "secondary_directions": {"secondary_metric": "higher"},
            "fidelity_agreement_tol": fidelity_agreement_tol,
        },
        constraints={
            "min_x": {"value": 0.0, "source": EvidenceSource.DOMAIN_HARD_RULE.value},
        },
        robustness_spec={"min_retention_ratio": 0.50},
        budget_limits=budget_limits,
    )


# =============================================================================
# Gate 1: Replicate-Aware Stochastic eval_cache, Billing, Unbiased Stderr,
#         Robustness worst_case_stderr, Budget Gate & Deterministic Compat
# =============================================================================
def test_gate1_stochastic_replicates_cache_isolation_billing_and_budget(tmp_path: Path) -> None:
    draws = [10.0, 12.0, 14.0, 16.0, 18.0]  # mean=14.0, s(ddof=1)=sqrt(10), stderr=sqrt(2)
    pert_draws = [9.0, 9.5, 10.5, 11.0]  # mean=10.0, s^2=(1+0.25+0.25+1)/3=2.5/3, stderr=sqrt(2.5/12)
    pack = _SyntheticStochasticPack(
        is_stochastic=True,
        noise_schedules={
            "noisy_single": [0.1, -0.3, 0.7, -0.5],
            "noisy_rep5": [v - 10.0 for v in draws],
            "noisy_rob": [0.2, -0.2, 0.4, -0.4],
            "noisy_rob_pert": [v - 9.5 for v in pert_draws],
        },
    )
    h = MetronHarness(workspace=tmp_path / "ws_stoch", domain_pack=pack)
    try:
        spec, _ = h.spec_init(_make_spec(max_calls=20))

        # 1a. Repeated calls with n_replicates=1 and replicate_id=None MUST NOT freeze first draw!
        c1, _ = h.candidate_canonicalize(
            raw_candidate={"design_id": "noisy_single", "base_score": 10.0},
            spec_digest=spec.spec_digest,
        )
        ev_a, _ = h.oracle_evaluate(
            candidate=c1,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.DIAGNOSTIC,
        )
        ev_b, _ = h.oracle_evaluate(
            candidate=c1,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.DIAGNOSTIC,
        )
        assert ev_a["cache_hit"] is False
        assert ev_b["cache_hit"] is False
        assert ev_a["cost"]["oracle_calls"] == 1
        assert ev_b["cost"]["oracle_calls"] == 1
        assert ev_a["metrics"]["score"] == pytest.approx(10.1)
        assert ev_b["metrics"]["score"] == pytest.approx(9.7)
        assert ev_a["record_id"] != ev_b["record_id"]
        assert h.journal.total_cost().oracle_calls == 2

        # 1b. Explicit replicate_id with n_replicates=1 caches ONLY that specific replicate_id!
        ev_r7_a, _ = h.oracle_evaluate(
            candidate=c1,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.DIAGNOSTIC,
            replicate_id=7,
        )
        ev_r7_b, _ = h.oracle_evaluate(
            candidate=c1,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.DIAGNOSTIC,
            replicate_id=7,
        )
        ev_r8, _ = h.oracle_evaluate(
            candidate=c1,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.DIAGNOSTIC,
            replicate_id=8,
        )
        assert ev_r7_a["cache_hit"] is False and ev_r7_a["cost"]["oracle_calls"] == 1
        assert ev_r7_b["cache_hit"] is True and ev_r7_b["cost"]["oracle_calls"] == 0
        assert ev_r7_b["metrics"]["score"] == pytest.approx(ev_r7_a["metrics"]["score"])
        assert ev_r7_b["record_id"] == ev_r7_a["record_id"]
        assert ev_r8["cache_hit"] is False and ev_r8["cost"]["oracle_calls"] == 1
        assert ev_r8["metrics"]["score"] != pytest.approx(ev_r7_a["metrics"]["score"])
        assert ev_r8["record_id"] != ev_r7_a["record_id"]
        assert h.journal.total_cost().oracle_calls == 4

        # 1c. n_replicates=5 bills exactly 5 calls, computes exact sample mean & unbiased stderr (ddof=1)
        c5, _ = h.candidate_canonicalize(
            raw_candidate={"design_id": "noisy_rep5", "base_score": 10.0},
            spec_digest=spec.spec_digest,
        )
        ev5, _ = h.oracle_evaluate(
            candidate=c5,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            n_replicates=5,
        )
        expected_mean = sum(draws) / 5.0
        expected_var = sum((v - expected_mean) ** 2 for v in draws) / 4.0
        expected_stderr = math.sqrt(expected_var / 5.0)
        assert ev5["cache_hit"] is False
        assert ev5["n_replicates"] == 5
        assert ev5["cost"]["oracle_calls"] == 5
        assert ev5["metrics"]["score"] == pytest.approx(expected_mean, rel=1e-12)
        assert ev5["metric_stderr"]["score"] == pytest.approx(expected_stderr, rel=1e-12)
        assert ev5["metric_stderr"]["secondary_metric"] == pytest.approx(0.0, abs=1e-12)
        assert h.journal.total_cost().oracle_calls == 9

        # Verify journal payload persistence of metric_stderr & n_replicates
        rec5 = h.journal.get_record(ev5["record_id"])
        assert rec5 is not None
        assert rec5["payload"]["n_replicates"] == 5
        assert rec5["payload"]["metric_stderr"]["score"] == pytest.approx(expected_stderr, rel=1e-12)

        # 1d. run_robustness=True on stochastic pack runs n_replicates per perturbation & records worst_case_stderr
        c_rob, _ = h.candidate_canonicalize(
            raw_candidate={"design_id": "noisy_rob", "base_score": 10.0},
            spec_digest=spec.spec_digest,
        )
        ev_rob, _ = h.oracle_evaluate(
            candidate=c_rob,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
            n_replicates=4,
        )
        expected_pert_mean = sum(pert_draws) / 4.0
        expected_pert_stderr = math.sqrt(
            sum((v - expected_pert_mean) ** 2 for v in pert_draws) / (3.0 * 4.0)
        )
        assert ev_rob["cost"]["oracle_calls"] == 8  # 4 nominal + 4 perturbation
        assert ev_rob["worst_case_metrics"]["score"] == pytest.approx(expected_pert_mean, rel=1e-12)
        assert ev_rob["worst_case_stderr"]["score"] == pytest.approx(expected_pert_stderr, rel=1e-12)
        rec_rob = h.journal.get_record(ev_rob["record_id"])
        assert rec_rob is not None
        assert rec_rob["payload"]["worst_case_stderr"]["score"] == pytest.approx(
            expected_pert_stderr, rel=1e-12
        )
        assert h.journal.total_cost().oracle_calls == 17  # 3 remaining out of 20

        # 1e. Hard budget gate blocks BEFORE spending when remaining (3) < n_replicates (5)
        invocations_before = pack.total_oracle_invocations
        with pytest.raises(BudgetExhaustedError):
            h.oracle_evaluate(
                candidate=c5,
                spec_digest=spec.spec_digest,
                assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                n_replicates=5,
            )
        assert pack.total_oracle_invocations == invocations_before
        assert h.journal.total_cost().oracle_calls == 17
        err_traces = h.journal.list_trace_events(only_errors=True)
        assert any(t["status"] == "budget_exhausted" for t in err_traces)

        # 1f. Invalid n_replicates / replicate_id rejected loudly
        for bad_n in (0, -3, MAX_ORACLE_REPLICATES + 1, True):
            with pytest.raises(ValueError):
                h.oracle_evaluate(
                    candidate=c1,
                    spec_digest=spec.spec_digest,
                    assessment_role=AssessmentRole.DIAGNOSTIC,
                    n_replicates=bad_n,  # type: ignore[arg-type]
                )
        with pytest.raises(ValueError):
            h.oracle_evaluate(
                candidate=c1,
                spec_digest=spec.spec_digest,
                assessment_role=AssessmentRole.DIAGNOSTIC,
                replicate_id=True,  # type: ignore[arg-type]
            )
    finally:
        h.close()

    # 1g. Deterministic pack (is_stochastic=False) preserves 100% unchanged cache & billing even if n_replicates > 1
    det_pack = _SyntheticStochasticPack(is_stochastic=False, noise_schedules={"det_c": [0.1, 0.9]})
    h_det = MetronHarness(workspace=tmp_path / "ws_det", domain_pack=det_pack)
    try:
        spec_d, _ = h_det.spec_init(_make_spec())
        cd, _ = h_det.candidate_canonicalize(
            raw_candidate={"design_id": "det_c", "base_score": 5.0},
            spec_digest=spec_d.spec_digest,
        )
        ev_d1, _ = h_det.oracle_evaluate(
            candidate=cd,
            spec_digest=spec_d.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            n_replicates=5,
        )
        ev_d2, _ = h_det.oracle_evaluate(
            candidate=cd,
            spec_digest=spec_d.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            n_replicates=5,
        )
        assert det_pack.total_oracle_invocations == 1
        assert ev_d1["n_replicates"] == 1
        assert ev_d1["metric_stderr"] == {}
        assert ev_d1["cost"]["oracle_calls"] == 1
        assert ev_d2["cache_hit"] is True
        assert ev_d2["cost"]["oracle_calls"] == 0
        assert ev_d2["metrics"]["score"] == pytest.approx(ev_d1["metrics"]["score"])
    finally:
        h_det.close()


# =============================================================================
# Gate 2: Statistical Significance (z * combined_stderr) in check_beat_the_paper
# =============================================================================
def test_gate2_beat_the_paper_statistical_significance_and_deterministic_compat(
    tmp_path: Path,
) -> None:
    # Noise schedule with mean=0 and std(ddof=1)=0.5 -> for n=4, stderr = 0.5 / 2 = 0.25?
    # Exact values: [-0.6, -0.2, 0.2, 0.6] -> mean=0.0, sum sq = 0.80, var=0.80/3, stderr=sqrt(0.80/12)=0.2581988897
    noisy_zero_mean = [-0.6, -0.2, 0.2, 0.6]
    pack = _SyntheticStochasticPack(
        is_stochastic=True,
        noise_schedules={
            "cand_ambiguous": noisy_zero_mean,
            "cand_ambiguous_pert": [0.0],
            "cand_clear_win": noisy_zero_mean,
            "cand_clear_win_pert": [0.0],
        },
    )
    h = MetronHarness(workspace=tmp_path / "ws_btp", domain_pack=pack)
    try:
        spec, _ = h.spec_init(_make_spec())

        # Seal baseline anchor with non-zero oracle_reproduced_stderr=0.15
        anchor = PaperBaselineAnchor(
            paper_id="stochastic-paper-2026",
            task_kind="paper_original",
            reported_primary=10.0,
            oracle_reproduced_primary=10.0,
            reproduction_tol_rel=0.05,
            oracle_secondary={"secondary_metric": 1.0},
            oracle_worst_case_primary=9.0,
            zone_c_digest=h.zone_c_digest,
            spec_digest=spec.spec_digest,
            oracle_reproduced_stderr=0.15,
        )
        anchor_id = h.anchor_register(anchor)
        loaded_anchor = h.journal.get_anchor(anchor_id)
        assert loaded_anchor == anchor
        assert loaded_anchor.oracle_reproduced_stderr == pytest.approx(0.15)

        # Ambiguous noisy gain: +0.30 > min_primary_margin(0.0), but combined_stderr = hypot(0.2582, 0.15) ≈ 0.2986
        # -> 1.96 * combined_stderr ≈ 0.5853 > 0.30 -> MUST FAIL statistical significance!
        c_amb, _ = h.candidate_canonicalize(
            raw_candidate={"design_id": "cand_ambiguous", "base_score": 10.30, "secondary_metric": 1.1},
            spec_digest=spec.spec_digest,
        )
        ev_amb, _ = h.oracle_evaluate(
            candidate=c_amb,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
            n_replicates=4,
        )
        assert ev_amb["admission_status"] == AdmissionStatus.ADMITTED.value

        btp_amb, _ = h.scientist_checkpoint(
            mode="check_beat_the_paper",
            candidate_record_id=ev_amb["record_id"],
            anchor_id=anchor_id,
            track="Track_S",
            higher_is_better=True,
            secondary_directions={"secondary_metric": "higher"},
        )
        exp_cand_se = ev_amb["metric_stderr"]["score"]
        exp_comb_se = math.hypot(exp_cand_se, 0.15)
        assert btp_amb["passed"] is False
        assert "primary_gain_not_statistically_significant" in btp_amb["blocking_reasons"]
        assert btp_amb["statistically_significant"] is False
        assert btp_amb["combined_stderr"] == pytest.approx(exp_comb_se, rel=1e-12)
        assert btp_amb["significance_z"] == pytest.approx(1.96)
        assert btp_amb["required_margin"] == pytest.approx(1.96 * exp_comb_se, rel=1e-12)

        # Clear separation: +1.00 > 1.96 * 0.2986 ≈ 0.5853 -> MUST PASS ADMITTED!
        c_win, _ = h.candidate_canonicalize(
            raw_candidate={"design_id": "cand_clear_win", "base_score": 11.00, "secondary_metric": 1.1},
            spec_digest=spec.spec_digest,
        )
        ev_win, _ = h.oracle_evaluate(
            candidate=c_win,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
            n_replicates=4,
        )
        btp_win, _ = h.scientist_checkpoint(
            mode="check_beat_the_paper",
            candidate_record_id=ev_win["record_id"],
            anchor_id=anchor_id,
            track="Track_S",
            higher_is_better=True,
            secondary_directions={"secondary_metric": "higher"},
        )
        assert btp_win["passed"] is True
        assert btp_win["statistically_significant"] is True
        assert btp_win["blocking_reasons"] == []
        assert btp_win["primary_gain"] == pytest.approx(1.0, rel=1e-9)

        # Custom significance_z=4.0 in Spec turns +1.00 into non-significant (4.0 * 0.2986 = 1.194 > 1.00)!
        spec_strict, _ = h.spec_init(_make_spec(significance_z=4.0))
        anchor_strict = PaperBaselineAnchor(
            paper_id="stochastic-paper-2026",
            task_kind="paper_original",
            reported_primary=10.0,
            oracle_reproduced_primary=10.0,
            reproduction_tol_rel=0.05,
            oracle_secondary={"secondary_metric": 1.0},
            oracle_worst_case_primary=9.0,
            zone_c_digest=h.zone_c_digest,
            spec_digest=spec_strict.spec_digest,
            oracle_reproduced_stderr=0.15,
        )
        anchor_strict_id = h.anchor_register(anchor_strict)
        c_win2, _ = h.candidate_canonicalize(
            raw_candidate={"design_id": "cand_clear_win", "base_score": 11.00, "secondary_metric": 1.1},
            spec_digest=spec_strict.spec_digest,
        )
        ev_win2, _ = h.oracle_evaluate(
            candidate=c_win2,
            spec_digest=spec_strict.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
            n_replicates=4,
        )
        btp_strict, _ = h.scientist_checkpoint(
            mode="check_beat_the_paper",
            candidate_record_id=ev_win2["record_id"],
            anchor_id=anchor_strict_id,
            track="Track_S",
            higher_is_better=True,
            secondary_directions={"secondary_metric": "higher"},
        )
        assert btp_strict["passed"] is False
        assert btp_strict["significance_z"] == pytest.approx(4.0)
        assert "primary_gain_not_statistically_significant" in btp_strict["blocking_reasons"]
    finally:
        h.close()

    # Deterministic pack (stderr=0.0) stays 100% unaffected with tiny gain > min_primary_margin
    det_pack = _SyntheticStochasticPack(is_stochastic=False)
    h_det = MetronHarness(workspace=tmp_path / "ws_btp_det", domain_pack=det_pack)
    try:
        spec_d, _ = h_det.spec_init(_make_spec())
        anchor_d = PaperBaselineAnchor(
            paper_id="det-paper",
            task_kind="paper_original",
            reported_primary=10.0,
            oracle_reproduced_primary=10.0,
            reproduction_tol_rel=0.05,
            oracle_secondary={"secondary_metric": 1.0},
            oracle_worst_case_primary=9.0,
            zone_c_digest=h_det.zone_c_digest,
            spec_digest=spec_d.spec_digest,
        )
        aid_d = h_det.anchor_register(anchor_d)
        c_det, _ = h_det.candidate_canonicalize(
            raw_candidate={"design_id": "det_tiny_gain", "base_score": 10.001, "secondary_metric": 1.0},
            spec_digest=spec_d.spec_digest,
        )
        ev_det, _ = h_det.oracle_evaluate(
            candidate=c_det,
            spec_digest=spec_d.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
        )
        btp_d, _ = h_det.scientist_checkpoint(
            mode="check_beat_the_paper",
            candidate_record_id=ev_det["record_id"],
            anchor_id=aid_d,
            track="Track_S",
            higher_is_better=True,
            secondary_directions={"secondary_metric": "higher"},
        )
        assert btp_d["passed"] is True
        assert btp_d["combined_stderr"] == 0.0
        assert btp_d["required_margin"] == 0.0
        assert btp_d["statistically_significant"] is True
    finally:
        h_det.close()


# =============================================================================
# Gate 3: Negative / NaN metric_stderr or oracle_reproduced_stderr Rejected Loudly
# =============================================================================
def test_gate3_invalid_stderr_rejected_loudly(tmp_path: Path) -> None:
    pack = _SyntheticStochasticPack(is_stochastic=True)
    ws = tmp_path / "ws_bad_stderr"
    h = MetronHarness(workspace=ws, domain_pack=pack)
    try:
        spec, spec_tid = h.spec_init(_make_spec())
        c_ok, _ = h.candidate_canonicalize(
            raw_candidate={"design_id": "clean", "base_score": 12.0, "secondary_metric": 1.0},
            spec_digest=spec.spec_digest,
        )
        ev_ok, _ = h.oracle_evaluate(
            candidate=c_ok,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
        )

        # 3a. Negative / NaN / Inf oracle_reproduced_stderr rejected at anchor_register AND flagged P1 in check_beat_the_paper
        for bad_se in (-0.05, float("nan"), float("inf")):
            bad_anchor = PaperBaselineAnchor(
                paper_id="bad-stderr-paper",
                task_kind="paper_original",
                reported_primary=10.0,
                oracle_reproduced_primary=10.0,
                reproduction_tol_rel=0.05,
                oracle_secondary={"secondary_metric": 1.0},
                oracle_worst_case_primary=9.0,
                zone_c_digest=h.zone_c_digest,
                spec_digest=spec.spec_digest,
                oracle_reproduced_stderr=bad_se,
            )
            with pytest.raises(ValueError, match="oracle_reproduced_stderr"):
                h.anchor_register(bad_anchor)

            btp_bad, _ = h.scientist_checkpoint(
                mode="check_beat_the_paper",
                candidate_record_id=ev_ok["record_id"],
                anchor=bad_anchor,
                track="Track_S",
                higher_is_better=True,
                secondary_directions={"secondary_metric": "higher"},
            )
            assert btp_bad["passed"] is False
            assert btp_bad["statistically_significant"] is False
            assert "p1_invalid_anchor_stderr" in btp_bad["blocking_reasons"]

        # 3b. Tampered negative or "nan" metric_stderr inside journal record flagged P1 in check_beat_the_paper & RSI
        good_anchor = PaperBaselineAnchor(
            paper_id="good-anchor",
            task_kind="paper_original",
            reported_primary=10.0,
            oracle_reproduced_primary=10.0,
            reproduction_tol_rel=0.05,
            oracle_secondary={"secondary_metric": 1.0},
            oracle_worst_case_primary=9.0,
            zone_c_digest=h.zone_c_digest,
            spec_digest=spec.spec_digest,
        )
        aid = h.anchor_register(good_anchor)

        for tampered_val in (-0.1, "nan"):
            c_tamp, _ = h.candidate_canonicalize(
                raw_candidate={
                    "design_id": f"tampered_{tampered_val}",
                    "base_score": 12.0,
                    "secondary_metric": 1.0,
                },
                spec_digest=spec.spec_digest,
            )
            ev_tamp, _ = h.oracle_evaluate(
                candidate=c_tamp,
                spec_digest=spec.spec_digest,
                assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                run_robustness=True,
            )
            # Simulate corrupted/tampered DB row with invalid metric_stderr
            conn = sqlite3.connect(str(ws / "metron_journal.sqlite"))
            try:
                row = conn.execute(
                    "SELECT body_json FROM records WHERE record_id = ?;",
                    (ev_tamp["record_id"],),
                ).fetchone()
                assert row is not None
                body = json.loads(row[0])
                body["payload"]["metric_stderr"] = {"score": tampered_val}
                conn.execute(
                    "UPDATE records SET body_json = ? WHERE record_id = ?;",
                    (json.dumps(body), ev_tamp["record_id"]),
                )
                conn.commit()
            finally:
                conn.close()

            btp_tamp, _ = h.scientist_checkpoint(
                mode="check_beat_the_paper",
                candidate_record_id=ev_tamp["record_id"],
                anchor_id=aid,
                track="Track_S",
                higher_is_better=True,
                secondary_directions={"secondary_metric": "higher"},
            )
            assert btp_tamp["passed"] is False
            assert btp_tamp["statistically_significant"] is False
            assert "p1_invalid_candidate_metric_stderr" in btp_tamp["blocking_reasons"]

        # Also prove RSI resolve_revision rejects tampered negative metric_stderr
        prop_bad, _ = h.rsi_propose_revision(
            problem_event_id=spec_tid,
            base_ref="base",
            candidate_ref="cand-bad-stderr",
            candidate_is_tool_digest=False,
            declared_scope={"domain": "synthetic"},
            task_ids=["t-bad-se"],
        )
        c_tamp_rsi, _ = h.candidate_canonicalize(
            raw_candidate={"design_id": "tampered_rsi", "base_score": 15.0, "secondary_metric": 1.0},
            spec_digest=spec.spec_digest,
        )
        ev_tamp_rsi, _ = h.oracle_evaluate(
            candidate=c_tamp_rsi,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
        )
        conn = sqlite3.connect(str(ws / "metron_journal.sqlite"))
        try:
            row = conn.execute(
                "SELECT body_json FROM records WHERE record_id = ?;",
                (ev_tamp_rsi["record_id"],),
            ).fetchone()
            assert row is not None
            body = json.loads(row[0])
            body["payload"]["metric_stderr"] = {"score": -0.25}
            conn.execute(
                "UPDATE records SET body_json = ? WHERE record_id = ?;",
                (json.dumps(body), ev_tamp_rsi["record_id"]),
            )
            conn.commit()
        finally:
            conn.close()

        with pytest.raises(ValueError, match="rsi_p1_invalid_metric_stderr"):
            h.rsi_resolve_revision(
                revision_id=prop_bad["revision_id"],
                disposition="adopt",
                paired_outcomes=[
                    PairedOutcome(
                        trial_id="p-bad-se",
                        task_id="t-bad-se",
                        base_record_id=ev_ok["record_id"],
                        candidate_record_id=ev_tamp_rsi["record_id"],
                        base_cost=CostVector(oracle_calls=1, compute_sec=0.01),
                        candidate_cost=CostVector(oracle_calls=1, compute_sec=0.01),
                        base_primary=ev_ok["metrics"]["score"],
                        candidate_primary=ev_tamp_rsi["metrics"]["score"],
                        higher_is_better=True,
                    )
                ],
            )

        # 3c. Negative significance_z in Spec raises ValueError loudly
        spec_bad_z, _ = h.spec_init(_make_spec(significance_z=-1.0))
        c_bz, _ = h.candidate_canonicalize(
            raw_candidate={"design_id": "bad_z", "base_score": 12.0, "secondary_metric": 1.0},
            spec_digest=spec_bad_z.spec_digest,
        )
        ev_bz, _ = h.oracle_evaluate(
            candidate=c_bz,
            spec_digest=spec_bad_z.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
        )
        anchor_bz = PaperBaselineAnchor(
            paper_id="bad-z",
            task_kind="paper_original",
            reported_primary=10.0,
            oracle_reproduced_primary=10.0,
            reproduction_tol_rel=0.05,
            oracle_secondary={"secondary_metric": 1.0},
            oracle_worst_case_primary=9.0,
            zone_c_digest=h.zone_c_digest,
            spec_digest=spec_bad_z.spec_digest,
        )
        with pytest.raises(ValueError, match="significance_z"):
            h.scientist_checkpoint(
                mode="check_beat_the_paper",
                candidate_record_id=ev_bz["record_id"],
                anchor=anchor_bz,
                track="Track_S",
                higher_is_better=True,
                secondary_directions={"secondary_metric": "higher"},
            )
    finally:
        h.close()


# =============================================================================
# Gate 4: RSI resolve_revision Blocks Noise-Masked Quality-Only Adoptions
# =============================================================================
def test_gate4_rsi_blocks_noise_masked_quality_only_adoption(tmp_path: Path) -> None:
    # Base noise schedule: [-0.6, -0.2, 0.2, 0.6] -> mean=0, stderr≈0.2582
    # Cand noise schedule: [-0.6, -0.2, 0.2, 0.6] -> mean=0, stderr≈0.2582
    # combined_stderr = hypot(0.2582, 0.2582) ≈ 0.36515 -> 1.96 * combined_stderr ≈ 0.7157
    sched = [-0.6, -0.2, 0.2, 0.6]
    pack = _SyntheticStochasticPack(
        is_stochastic=True,
        noise_schedules={
            "rsi_base": sched,
            "rsi_noisy_small_gain": sched,
            "rsi_clear_gain": sched,
            "rsi_eff_gain": sched,
        },
    )
    h = MetronHarness(workspace=tmp_path / "ws_rsi", domain_pack=pack)
    try:
        spec, spec_tid = h.spec_init(_make_spec())
        c_base, _ = h.candidate_canonicalize(
            raw_candidate={"design_id": "rsi_base", "base_score": 10.0},
            spec_digest=spec.spec_digest,
        )
        ev_base, _ = h.oracle_evaluate(
            candidate=c_base,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            n_replicates=4,
        )

        # Propose revision #1 (noise-masked small quality gain +0.30 <= 0.7157, 0 oracle savings)
        prop1, _ = h.rsi_propose_revision(
            problem_event_id=spec_tid,
            base_ref="baseline-v1",
            candidate_ref="method-noisy-v2",
            candidate_is_tool_digest=False,
            declared_scope={"domain": "synthetic_stochastic"},
            task_ids=["t-noisy"],
            min_oracle_cost_reduction=0.0,
        )
        c_small, _ = h.candidate_canonicalize(
            raw_candidate={"design_id": "rsi_noisy_small_gain", "base_score": 10.30},
            spec_digest=spec.spec_digest,
        )
        ev_small, _ = h.oracle_evaluate(
            candidate=c_small,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            n_replicates=4,
        )
        outcome_small = PairedOutcome(
            trial_id="trial-noisy-1",
            task_id="t-noisy",
            base_record_id=ev_base["record_id"],
            candidate_record_id=ev_small["record_id"],
            base_cost=CostVector(oracle_calls=4, compute_sec=0.04),
            candidate_cost=CostVector(oracle_calls=4, compute_sec=0.04),
            base_primary=ev_base["metrics"]["score"],
            candidate_primary=ev_small["metrics"]["score"],
            higher_is_better=True,
        )
        with pytest.raises(ValueError, match="rsi_quality_gain_not_statistically_significant"):
            h.rsi_resolve_revision(
                revision_id=prop1["revision_id"],
                disposition="adopt",
                paired_outcomes=[outcome_small],
            )

        # Recording 'retain' succeeds and exposes full statistical_significance audit
        ret1, _ = h.rsi_resolve_revision(
            revision_id=prop1["revision_id"],
            disposition="retain",
            paired_outcomes=[outcome_small],
            notes="Gain masked by replicate noise; retained baseline.",
        )
        assert ret1["disposition"] == "retain"
        assert "rsi_quality_gain_not_statistically_significant" in ret1["adoption_blockers"]
        ss = ret1["statistical_significance"]
        assert ss["is_stochastic"] is True
        assert ss["statistically_significant"] is False
        exp_comb = math.hypot(
            ev_base["metric_stderr"]["score"], ev_small["metric_stderr"]["score"]
        )
        assert ss["mean_combined_stderr"] == pytest.approx(exp_comb, rel=1e-12)
        assert ss["per_task_combined_stderr"]["t-noisy"] == pytest.approx(exp_comb, rel=1e-12)

        # Propose revision #2 (clear quality gain +1.50 > 0.7157, 0 oracle savings -> ADOPTS!)
        prop2, _ = h.rsi_propose_revision(
            problem_event_id=spec_tid,
            base_ref="baseline-v1",
            candidate_ref="method-clear-v3",
            candidate_is_tool_digest=False,
            declared_scope={"domain": "synthetic_stochastic"},
            task_ids=["t-clear"],
            min_oracle_cost_reduction=0.0,
        )
        c_clear, _ = h.candidate_canonicalize(
            raw_candidate={"design_id": "rsi_clear_gain", "base_score": 11.50},
            spec_digest=spec.spec_digest,
        )
        ev_clear, _ = h.oracle_evaluate(
            candidate=c_clear,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            n_replicates=4,
        )
        res_clear, _ = h.rsi_resolve_revision(
            revision_id=prop2["revision_id"],
            disposition="adopt",
            paired_outcomes=[
                PairedOutcome(
                    trial_id="trial-clear-1",
                    task_id="t-clear",
                    base_record_id=ev_base["record_id"],
                    candidate_record_id=ev_clear["record_id"],
                    base_cost=CostVector(oracle_calls=4, compute_sec=0.04),
                    candidate_cost=CostVector(oracle_calls=4, compute_sec=0.04),
                    base_primary=ev_base["metrics"]["score"],
                    candidate_primary=ev_clear["metrics"]["score"],
                    higher_is_better=True,
                )
            ],
        )
        assert res_clear["disposition"] == "adopt"
        assert res_clear["amortization_status"] == "unamortized_single_task_quality_only"
        assert res_clear["statistical_significance"]["statistically_significant"] is True

        # Propose revision #3 (amortized efficiency win: 20 -> 4 calls with tiny non-degraded +0.10 delta -> ADOPTS!)
        prop3, _ = h.rsi_propose_revision(
            problem_event_id=spec_tid,
            base_ref="baseline-v1",
            candidate_ref="method-fast-v4",
            candidate_is_tool_digest=False,
            declared_scope={"domain": "synthetic_stochastic"},
            task_ids=["t-eff"],
            min_oracle_cost_reduction=0.5,
        )
        c_eff, _ = h.candidate_canonicalize(
            raw_candidate={"design_id": "rsi_eff_gain", "base_score": 10.10},
            spec_digest=spec.spec_digest,
        )
        ev_eff, _ = h.oracle_evaluate(
            candidate=c_eff,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            n_replicates=4,
        )
        res_eff, _ = h.rsi_resolve_revision(
            revision_id=prop3["revision_id"],
            disposition="adopt",
            paired_outcomes=[
                PairedOutcome(
                    trial_id="trial-eff-1",
                    task_id="t-eff",
                    base_record_id=ev_base["record_id"],
                    candidate_record_id=ev_eff["record_id"],
                    base_cost=CostVector(oracle_calls=20, compute_sec=0.20),
                    candidate_cost=CostVector(oracle_calls=4, compute_sec=0.04),
                    base_primary=ev_base["metrics"]["score"],
                    candidate_primary=ev_eff["metrics"]["score"],
                    higher_is_better=True,
                )
            ],
        )
        assert res_eff["disposition"] == "adopt"
        assert res_eff["amortization_status"] == "amortized_efficiency_gain"
    finally:
        h.close()


# =============================================================================
# Gate 5: Active Multi-Fidelity Residual Feed (export_multifidelity_residuals)
# =============================================================================
def test_gate5_export_multifidelity_residuals_and_persistence(tmp_path: Path) -> None:
    snap_fault = Fault(
        code="SYNTH_EXACT_INSTABILITY",
        stage="postflight",
        exactness=Exactness.EXACT,
        consequence=Consequence.WRONG_SIZE,
        message="High-fidelity instability detected.",
    )
    pack = _SyntheticStochasticPack(
        is_stochastic=False,
        tier_overrides={
            # Mirage: ref=10.0 vs hf=6.0 -> residual=-4.0, rel_diff=4/6=0.6667 > 0.15 -> CORE_F06!
            ("cand_mirage", "reference"): (10.0, ()),
            ("cand_mirage", "high_fidelity"): (6.0, ()),
            # Consistent: ref=10.0 vs hf=10.5 -> residual=+0.5, rel_diff=0.5/10.5=0.0476 <= 0.15 -> no F06!
            ("cand_consistent", "reference"): (10.0, ()),
            ("cand_consistent", "high_fidelity"): (10.5, ()),
            # Also evaluate cand_consistent at experimental tier to test high_tier="*"
            ("cand_consistent", "experimental"): (10.8, ()),
            # Asymmetric EXACT fault at high_fidelity despite close primary metric
            ("cand_exact_fail", "reference"): (10.0, ()),
            ("cand_exact_fail", "high_fidelity"): (9.8, (snap_fault,)),
            # Reference-only candidate (must be excluded from paired residual feed)
            ("cand_ref_only", "reference"): (11.0, ()),
        },
    )
    ws = tmp_path / "ws_residuals"
    h = MetronHarness(workspace=ws, domain_pack=pack)
    try:
        spec, _ = h.spec_init(_make_spec(fidelity_agreement_tol=0.15))

        cands: dict[str, CanonicalCandidate] = {}
        eval_ids: dict[tuple[str, str], str] = {}
        for did, xval in [
            ("cand_mirage", 1.5),
            ("cand_consistent", 2.5),
            ("cand_exact_fail", 3.5),
            ("cand_ref_only", 4.5),
        ]:
            c, _ = h.candidate_canonicalize(
                raw_candidate={"design_id": did, "base_score": 10.0, "x": xval},
                spec_digest=spec.spec_digest,
            )
            cands[did] = c
            ev_ref, _ = h.oracle_evaluate(
                candidate=c,
                spec_digest=spec.spec_digest,
                assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                fidelity_tier="reference",
            )
            eval_ids[(did, "reference")] = ev_ref["record_id"]

            if did != "cand_ref_only":
                grant, _ = h.authority_request(
                    action=AuthorityAction.HIGH_FIDELITY_ORACLE,
                    subject_digest=c.candidate_digest,
                    signer_role="scientist",
                    signer_id="dr-v07",
                    reason="High-fidelity residual calibration",
                )
                ev_hf, _ = h.oracle_evaluate(
                    candidate=c,
                    spec_digest=spec.spec_digest,
                    assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                    fidelity_tier="high_fidelity",
                    authority_grant_id=grant.grant_id,
                )
                eval_ids[(did, "high_fidelity")] = ev_hf["record_id"]

                if did == "cand_consistent":
                    ev_exp, _ = h.oracle_evaluate(
                        candidate=c,
                        spec_digest=spec.spec_digest,
                        assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                        fidelity_tier="experimental",
                        authority_grant_id=grant.grant_id,
                    )
                    eval_ids[(did, "experimental")] = ev_exp["record_id"]

        rows = h.export_multifidelity_residuals(spec.spec_digest)
        assert len(rows) == 3  # cand_ref_only excluded
        by_did = {r["raw_candidate"]["design_id"]: r for r in rows}
        assert set(by_did.keys()) == {"cand_mirage", "cand_consistent", "cand_exact_fail"}

        r_mir = by_did["cand_mirage"]
        assert r_mir["candidate_digest"] == cands["cand_mirage"].candidate_digest
        assert r_mir["descriptors"]["x"] == pytest.approx(1.5)
        assert r_mir["low_tier"] == "reference"
        assert r_mir["high_tier"] == "high_fidelity"
        assert r_mir["low_record_id"] == eval_ids[("cand_mirage", "reference")]
        assert r_mir["high_record_id"] == eval_ids[("cand_mirage", "high_fidelity")]
        assert r_mir["primary_metric"] == "score"
        assert r_mir["low_primary"] == pytest.approx(10.0)
        assert r_mir["high_primary"] == pytest.approx(6.0)
        assert r_mir["primary_residual"] == pytest.approx(-4.0)
        assert r_mir["primary_rel_diff"] == pytest.approx(4.0 / 6.0, rel=1e-12)
        assert r_mir["has_core_f06"] is True
        assert CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT in r_mir["high_exact_faults"]
        assert r_mir["low_metrics"]["score"] == pytest.approx(10.0)
        assert r_mir["high_metrics"]["score"] == pytest.approx(6.0)

        r_ok = by_did["cand_consistent"]
        assert r_ok["low_primary"] == pytest.approx(10.0)
        assert r_ok["high_primary"] == pytest.approx(10.5)
        assert r_ok["primary_residual"] == pytest.approx(0.5)
        assert r_ok["primary_rel_diff"] == pytest.approx(0.5 / 10.5, rel=1e-12)
        assert r_ok["has_core_f06"] is False
        assert r_ok["high_exact_faults"] == []

        r_fail = by_did["cand_exact_fail"]
        assert r_fail["low_primary"] == pytest.approx(10.0)
        assert r_fail["high_primary"] == pytest.approx(9.8)
        assert r_fail["primary_residual"] == pytest.approx(-0.2)
        assert r_fail["has_core_f06"] is True
        assert "SYNTH_EXACT_INSTABILITY" in r_fail["high_exact_faults"]
        assert CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT in r_fail["high_exact_faults"]

        # Wildcard high_tier="*" emits both (reference, high_fidelity) and (reference, experimental)
        rows_wild = h.export_multifidelity_residuals(
            spec.spec_digest, low_tier="reference", high_tier="*"
        )
        assert len(rows_wild) == 4
        exp_rows = [r for r in rows_wild if r["high_tier"] == "experimental"]
        assert len(exp_rows) == 1
        assert exp_rows[0]["raw_candidate"]["design_id"] == "cand_consistent"
        assert exp_rows[0]["primary_residual"] == pytest.approx(0.8)
    finally:
        h.close()

    # Reopen a brand-new MetronHarness on the same SQLite journal -> exact same residual rows!
    h2 = MetronHarness(workspace=ws, domain_pack=pack)
    try:
        sp2 = h2.journal.get_latest_spec()
        rows_reopened = h2.export_multifidelity_residuals(sp2.spec_digest)
        assert rows_reopened == rows
    finally:
        h2.close()


# =============================================================================
# Gate 6: MCP role="agent" Remains Strictly 18 Tools & Forwards n_replicates
# =============================================================================
def test_gate6_mcp_18_tools_invariant_and_n_replicates_forwarding(tmp_path: Path) -> None:
    sched = [-0.4, -0.2, 0.0, 0.2, 0.4]
    pack = _SyntheticStochasticPack(is_stochastic=True, noise_schedules={"mcp_cand": sched})
    server, h = build_mcp_server(
        workspace=tmp_path / "ws_mcp",
        domain_pack=pack,
        role="agent",
    )
    try:
        tools = asyncio.run(server.list_tools())
        names = {t.name for t in tools}
        assert len(names) == 18

        oe_tool = next(t for t in tools if t.name == "oracle_evaluate")
        oe_schema = getattr(oe_tool, "input_schema", getattr(oe_tool, "inputSchema", {}))
        assert "n_replicates" in oe_schema.get("properties", {})

        spec, _ = h.spec_init(_make_spec())
        resp = _call_mcp(
            server,
            "oracle_evaluate",
            {
                "spec_digest": spec.spec_digest,
                "assessment_role": "independent_validation",
                "raw_candidate": {"design_id": "mcp_cand", "base_score": 20.0},
                "n_replicates": 5,
            },
        )
        assert resp["ok"] is True
        ev = resp["evaluation"]
        assert ev["n_replicates"] == 5
        assert ev["cost"]["oracle_calls"] == 5
        assert ev["metrics"]["score"] == pytest.approx(20.0, rel=1e-12)
        expected_se = math.sqrt(sum(v * v for v in sched) / (4.0 * 5.0))
        assert ev["metric_stderr"]["score"] == pytest.approx(expected_se, rel=1e-12)

        # Invalid n_replicates over MCP returns structured JSON error envelope
        bad_resp = _call_mcp(
            server,
            "oracle_evaluate",
            {
                "spec_digest": spec.spec_digest,
                "assessment_role": "diagnostic",
                "raw_candidate": {"design_id": "mcp_cand", "base_score": 20.0},
                "n_replicates": 0,
            },
        )
        assert bad_resp["ok"] is False
        assert bad_resp["error_type"] == "ValueError"
    finally:
        h.close()


# =============================================================================
# Gate 7: Adversarial Penetration Regressions (from #85 audit)
# =============================================================================
def test_gate7_v07_penetration_regressions(tmp_path: Path) -> None:
    # 7a. Stochastic single-draw loophole blocked in check_beat_the_paper AND RSI
    pack = _SyntheticStochasticPack(is_stochastic=True)
    h = MetronHarness(workspace=tmp_path / "ws_p7_single", domain_pack=pack)
    try:
        spec, spec_tid = h.spec_init(_make_spec())
        c_lucky, _ = h.candidate_canonicalize(
            raw_candidate={"design_id": "lucky_single", "base_score": 15.0, "secondary_metric": 1.1},
            spec_digest=spec.spec_digest,
        )
        ev_lucky, _ = h.oracle_evaluate(
            candidate=c_lucky,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
            n_replicates=1,
        )
        assert ev_lucky["is_stochastic"] is True
        rec_lucky = h.journal.get_record(ev_lucky["record_id"])
        assert rec_lucky is not None
        assert rec_lucky["payload"]["is_stochastic"] is True

        # Blocked both when anchor_stderr == 0.0 AND when anchor_stderr == 0.1
        for anc_se in (0.0, 0.1):
            anc = PaperBaselineAnchor(
                paper_id=f"single-draw-paper-{anc_se}",
                task_kind="paper_original",
                reported_primary=10.0,
                oracle_reproduced_primary=10.0,
                reproduction_tol_rel=0.05,
                oracle_secondary={"secondary_metric": 1.0},
                oracle_worst_case_primary=9.0,
                zone_c_digest=h.zone_c_digest,
                spec_digest=spec.spec_digest,
                oracle_reproduced_stderr=anc_se,
            )
            aid = h.anchor_register(anc)
            btp, _ = h.scientist_checkpoint(
                mode="check_beat_the_paper",
                candidate_record_id=ev_lucky["record_id"],
                anchor_id=aid,
                track="Track_S",
                higher_is_better=True,
                secondary_directions={"secondary_metric": "higher"},
            )
            assert btp["passed"] is False
            assert btp["statistically_significant"] is False
            assert "stochastic_single_draw_unquantified_uncertainty" in btp["blocking_reasons"]

        # Analogous RSI single-draw quality-only loophole blocked
        prop_sd, _ = h.rsi_propose_revision(
            problem_event_id=spec_tid,
            base_ref="base",
            candidate_ref="lucky-single-method",
            candidate_is_tool_digest=False,
            declared_scope={"domain": "synthetic"},
            task_ids=["t-single"],
        )
        c_post, _ = h.candidate_canonicalize(
            raw_candidate={"design_id": "lucky_post", "base_score": 18.0, "secondary_metric": 1.1},
            spec_digest=spec.spec_digest,
        )
        ev_post, _ = h.oracle_evaluate(
            candidate=c_post,
            spec_digest=spec.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            n_replicates=1,
        )
        with pytest.raises(ValueError, match="rsi_stochastic_single_draw_unquantified_uncertainty"):
            h.rsi_resolve_revision(
                revision_id=prop_sd["revision_id"],
                disposition="adopt",
                paired_outcomes=[
                    PairedOutcome(
                        trial_id="p-sd",
                        task_id="t-single",
                        base_record_id=ev_lucky["record_id"],
                        candidate_record_id=ev_post["record_id"],
                        base_cost=CostVector(oracle_calls=2, compute_sec=0.02),
                        candidate_cost=CostVector(oracle_calls=2, compute_sec=0.02),
                        base_primary=ev_lucky["metrics"]["score"],
                        candidate_primary=ev_post["metrics"]["score"],
                        higher_is_better=True,
                    )
                ],
            )
    finally:
        h.close()

    # Pack-supplied metric_stderr > 0 with n_replicates=1 IS quantified and passes when gain > z * stderr
    class _PackSuppliedStderr(_SyntheticStochasticPack):
        def evaluate_reference(
            self,
            candidate: CanonicalCandidate,
            spec: Spec,
            fidelity_tier: str = "reference",
        ) -> OracleEvaluation:
            base = super().evaluate_reference(candidate, spec, fidelity_tier=fidelity_tier)
            return OracleEvaluation(
                candidate_digest=base.candidate_digest,
                spec_digest=base.spec_digest,
                fidelity_tier=base.fidelity_tier,
                metrics=base.metrics,
                evidence_source=base.evidence_source,
                postflight_faults=base.postflight_faults,
                cost=base.cost,
                metric_stderr={"score": 0.1},
                n_replicates=1,
            )

    h_se = MetronHarness(workspace=tmp_path / "ws_p7_pack_se", domain_pack=_PackSuppliedStderr())
    try:
        spec_se, _ = h_se.spec_init(_make_spec())
        c_se, _ = h_se.candidate_canonicalize(
            raw_candidate={"design_id": "pack_se_win", "base_score": 11.0, "secondary_metric": 1.1},
            spec_digest=spec_se.spec_digest,
        )
        ev_se, _ = h_se.oracle_evaluate(
            candidate=c_se,
            spec_digest=spec_se.spec_digest,
            assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
            run_robustness=True,
            n_replicates=1,
        )
        anc_se = PaperBaselineAnchor(
            paper_id="pack-se-paper",
            task_kind="paper_original",
            reported_primary=10.0,
            oracle_reproduced_primary=10.0,
            reproduction_tol_rel=0.05,
            oracle_secondary={"secondary_metric": 1.0},
            oracle_worst_case_primary=9.0,
            zone_c_digest=h_se.zone_c_digest,
            spec_digest=spec_se.spec_digest,
            oracle_reproduced_stderr=0.1,
        )
        aid_se = h_se.anchor_register(anc_se)
        btp_se, _ = h_se.scientist_checkpoint(
            mode="check_beat_the_paper",
            candidate_record_id=ev_se["record_id"],
            anchor_id=aid_se,
            track="Track_S",
            higher_is_better=True,
            secondary_directions={"secondary_metric": "higher"},
        )
        assert btp_se["passed"] is True
        assert btp_se["statistically_significant"] is True
    finally:
        h_se.close()

    # 7b. Combined upfront budget gate for stochastic n_replicates + run_robustness=True (0 wasted calls)
    class _TwoPertStochasticPack(_SyntheticStochasticPack):
        def perturb(self, candidate: CanonicalCandidate, spec: Spec) -> list[CanonicalCandidate]:
            p = candidate.canonical_payload
            did = str(p["design_id"])
            return [
                self.canonicalize(
                    {"design_id": f"{did}_p{i}", "base_score": float(p["base_score"]) * 0.95},
                    spec,
                )
                for i in (1, 2)
            ]

    pack_2p = _TwoPertStochasticPack(is_stochastic=True)
    h_2p = MetronHarness(workspace=tmp_path / "ws_p7_comb_budget", domain_pack=pack_2p)
    try:
        spec_2p, _ = h_2p.spec_init(_make_spec(max_calls=5))
        c_2p, _ = h_2p.candidate_canonicalize(
            raw_candidate={"design_id": "comb_budget", "base_score": 10.0},
            spec_digest=spec_2p.spec_digest,
        )
        with pytest.raises(BudgetExhaustedError):
            h_2p.oracle_evaluate(
                candidate=c_2p,
                spec_digest=spec_2p.spec_digest,
                assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                run_robustness=True,
                n_replicates=3,  # (1 + 2) * 3 = 9 > 5
            )
        assert pack_2p.total_oracle_invocations == 0
        assert h_2p.journal.total_cost().oracle_calls == 0
    finally:
        h_2p.close()

    # 7c. Multi-call draw overrun guard (each draw bills 2 calls, max=3, n_replicates=3 -> stops at 2 <= 3!)
    class _TwoCallDrawPack(_SyntheticStochasticPack):
        def evaluate_reference(
            self,
            candidate: CanonicalCandidate,
            spec: Spec,
            fidelity_tier: str = "reference",
        ) -> OracleEvaluation:
            base = super().evaluate_reference(candidate, spec, fidelity_tier=fidelity_tier)
            return OracleEvaluation(
                candidate_digest=base.candidate_digest,
                spec_digest=base.spec_digest,
                fidelity_tier=base.fidelity_tier,
                metrics=base.metrics,
                evidence_source=base.evidence_source,
                postflight_faults=base.postflight_faults,
                cost=CostVector(oracle_calls=2, compute_sec=0.02, wall_sec=0.02),
            )

    pack_2c = _TwoCallDrawPack(is_stochastic=True)
    h_2c = MetronHarness(workspace=tmp_path / "ws_p7_multicall", domain_pack=pack_2c)
    try:
        spec_2c, _ = h_2c.spec_init(_make_spec(max_calls=3))
        c_2c, _ = h_2c.candidate_canonicalize(
            raw_candidate={"design_id": "multicall", "base_score": 10.0},
            spec_digest=spec_2c.spec_digest,
        )
        with pytest.raises(BudgetExhaustedError) as exc_info:
            h_2c.oracle_evaluate(
                candidate=c_2c,
                spec_digest=spec_2c.spec_digest,
                assessment_role=AssessmentRole.DIAGNOSTIC,
                n_replicates=3,
            )
        assert exc_info.value.partial_cost is not None
        assert exc_info.value.partial_cost.oracle_calls == 2
        assert pack_2c.total_oracle_invocations == 1
        assert h_2c.journal.total_cost().oracle_calls == 2  # Never overran max=3!
    finally:
        h_2c.close()

    # 7d. MCP StrictInt rejects boolean/float/string n_replicates + empty batch validates n_replicates
    srv, h_mcp = build_mcp_server(
        workspace=tmp_path / "ws_p7_mcp",
        domain_pack=_SyntheticStochasticPack(is_stochastic=True),
        role="agent",
    )
    try:
        spec_m, _ = h_mcp.spec_init(_make_spec())
        for bad_val in (True, False, 1.5, "2"):
            with pytest.raises(Exception):
                asyncio.run(
                    srv.call_tool(
                        "oracle_evaluate",
                        {
                            "spec_digest": spec_m.spec_digest,
                            "assessment_role": "diagnostic",
                            "raw_candidate": {"design_id": "b", "base_score": 10.0},
                            "n_replicates": bad_val,
                        },
                    )
                )
        with pytest.raises(Exception):
            asyncio.run(
                srv.call_tool(
                    "oracle_evaluate_batch",
                    {
                        "raw_candidates": [],
                        "spec_digest": spec_m.spec_digest,
                        "assessment_role": "diagnostic",
                        "n_replicates": True,
                    },
                )
            )
        for bad_batch_n in (0, -1, True):
            with pytest.raises(ValueError):
                h_mcp.oracle_evaluate_batch(
                    raw_candidates=[],
                    spec_digest=spec_m.spec_digest,
                    assessment_role=AssessmentRole.DIAGNOSTIC,
                    n_replicates=bad_batch_n,  # type: ignore[arg-type]
                )

        # 7e. export_multifidelity_residuals self-pair guard & high_primary == 0.0 safety
        zero_pack = _SyntheticStochasticPack(
            is_stochastic=False,
            tier_overrides={
                ("zero_hf", "reference"): (1.0, ()),
                ("zero_hf", "high_fidelity"): (0.0, ()),
            },
        )
        h_z = MetronHarness(workspace=tmp_path / "ws_p7_zero_hf", domain_pack=zero_pack)
        try:
            sp_z, _ = h_z.spec_init(_make_spec())
            cz, _ = h_z.candidate_canonicalize(
                raw_candidate={"design_id": "zero_hf", "base_score": 1.0},
                spec_digest=sp_z.spec_digest,
            )
            h_z.oracle_evaluate(
                candidate=cz,
                spec_digest=sp_z.spec_digest,
                assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                fidelity_tier="reference",
            )
            g_z, _ = h_z.authority_request(
                action=AuthorityAction.HIGH_FIDELITY_ORACLE,
                subject_digest=cz.candidate_digest,
                signer_role="scientist",
                signer_id="dr-v07",
                reason="Zero-value HF check",
            )
            h_z.oracle_evaluate(
                candidate=cz,
                spec_digest=sp_z.spec_digest,
                assessment_role=AssessmentRole.INDEPENDENT_VALIDATION,
                fidelity_tier="high_fidelity",
                authority_grant_id=g_z.grant_id,
            )
            assert (
                h_z.export_multifidelity_residuals(
                    sp_z.spec_digest, low_tier="reference", high_tier="reference"
                )
                == []
            )
            z_rows = h_z.export_multifidelity_residuals(sp_z.spec_digest)
            assert len(z_rows) == 1
            assert z_rows[0]["high_primary"] == 0.0
            assert math.isfinite(z_rows[0]["primary_rel_diff"])
            assert z_rows[0]["primary_residual"] == pytest.approx(-1.0)
            assert h_z.export_multifidelity_residuals("spec:nonexistent") == []
        finally:
            h_z.close()
    finally:
        h_mcp.close()
