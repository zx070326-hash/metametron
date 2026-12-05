"""Suite 3: Layer 1 `EvolvingVerifier` ($V_0 -> V_t$), T1 Conformal Router, T2 OS-Isolated Taste, Ratchet & Side Bonus."""

from __future__ import annotations

from pathlib import Path

from metron.baselines import PromptJudgeVerifier
from metron.verifier import (
    CandidateRecord,
    EvolvingVerifier,
    ExecutableTasteChecker,
    HarborFidelityRouter,
    HumanFeedback,
    VerifierEvolver,
    VerifierSnapshot,
    evaluate_executable_taste_checker,
    evaluate_mimic_human,
    export_dpo_distillation_pack,
    export_model_judgment_bench,
    export_sdpo_distillation_pack,
    make_rlvr_reward_fn,
    verify_executable_taste_checker,
)


def test_t1_harbor_fidelity_router_conformal_safe_replacement() -> None:
    """Verify T1 conformal router achieves safe oracle replacement with 0% false replacement."""
    def lf_fn(cand: dict) -> dict:
        x = float(cand["x"])
        m = -0.35 + 0.08 * x
        return {"passed": m >= 0.0, "primary_score": 0.5 + 0.04 * x, "min_margin": m}

    def hf_fn(cand: dict) -> dict:
        x = float(cand["x"])
        m = -0.35 + 0.08 * x + (0.012 if int(round(x)) % 2 == 0 else -0.012)
        return {"passed": m >= 0.0, "primary_score": 0.5 + 0.04 * x, "min_margin": m}

    router = HarborFidelityRouter(
        low_fid_fn=lf_fn, high_fid_fn=hf_fn, conformal_alpha=0.10, min_calibration_samples=6,
    )
    router.calibrate([{"x": float(i)} for i in range(8)])

    # Clear infeasible point inside envelope -> SAFE_REJECT_LF (oracle safely replaced!)
    dec_reject = router.route({"x": 0.5})
    assert dec_reject.action == "SAFE_REJECT_LF" and dec_reject.oracle_replaced is True

    # Near feasibility boundary -> MUST escalate to exact oracle (0% false replacement!)
    dec_border = router.route({"x": 4.4})
    assert dec_border.action == "ESCALATE_TO_ORACLE" and dec_border.oracle_replaced is False
    assert router.stats().false_replacements == 0


def test_t2_executable_taste_checker_os_isolation_and_timeout_kill() -> None:
    """Verify T2 Python checkers execute in isolated `python -I` subprocesses and kill infinite loops cleanly."""
    good_chk = ExecutableTasteChecker(
        checker_id="chk_max_layers", domain_id="photonics", severity="hard_reject",
        description="At most 4 distinct materials.",
        source_code=(
            "def check_taste(candidate, report):\n"
            "    d = (report.get('descriptors') or {}).get('distinct_materials')\n"
            "    if d is None:\n"
            "        return {'passed': True, 'margin': None, 'reason': 'missing', 'details': {}}\n"
            "    ok = float(d) <= 4.0\n"
            "    return {'passed': ok, 'margin': 4.0 - float(d), 'reason': 'ok' if ok else 'too_many_materials', 'details': {}}\n"
        ),
    )
    ok_verify, errs = verify_executable_taste_checker(good_chk)
    assert ok_verify and not errs
    c_fail = CandidateRecord("cf", "t1", "photonics", {"distinct_materials": 6}, {"s": 0.8}, 0.8, perturbed_feasible=True)
    c_pass = CandidateRecord("cp", "t1", "photonics", {"distinct_materials": 3}, {"s": 0.8}, 0.8, perturbed_feasible=True)
    ok_fail, fail_dict = evaluate_executable_taste_checker(good_chk, c_fail)
    assert ok_fail is False and fail_dict is not None and fail_dict["margin"] == -2.0
    ok_pass, pass_dict = evaluate_executable_taste_checker(good_chk, c_pass)
    assert ok_pass is True and pass_dict is None

    # Timeout kill check
    hang_chk = ExecutableTasteChecker(
        checker_id="chk_hang", domain_id="photonics", severity="hard_reject",
        description="Infinite loop adversarial checker.",
        source_code="def check_taste(candidate, report):\n    while True:\n        pass\n",
    )
    ok_h, h_errs = verify_executable_taste_checker(hang_chk, timeout_sec=0.8)
    assert not ok_h and any("timeout" in e.lower() or "timed out" in e.lower() for e in h_errs)


def test_verifier_evolution_consistency_ratchet_mimic_human_and_side_bonus(tmp_path: Path) -> None:
    """Verify Signal 1 V0->V1->V2 Consistency Ratchet, blind Mimic-Human vs PromptJudge, and Side Bonus exports."""
    dom = "photonics"
    cands = {
        "c_unmfg": CandidateRecord("c_unmfg", "t1", dom, {"distinct_materials": 6, "min_thick_nm": 18.0, "total_thick_um": 2.1}, {"score": 0.85}, 0.85, perturbed_feasible=True),
        "c_thin": CandidateRecord("c_thin", "t1", dom, {"distinct_materials": 3, "min_thick_nm": 6.0, "total_thick_um": 1.8}, {"score": 0.86}, 0.86, perturbed_feasible=True),
        "c_clean": CandidateRecord("c_clean", "t1", dom, {"distinct_materials": 3, "min_thick_nm": 20.0, "total_thick_um": 1.6}, {"score": 0.84}, 0.84, perturbed_feasible=True),
    }
    fb_r1 = [
        HumanFeedback(
            "fb1", 1, dom, "critique", ("c_unmfg",), human_approved=False,
            rationale="Reject stacks with distinct_materials > 4; keep distinct_materials <= 4.",
            extracted_rules=({"tier": "t2", "predicate_id": "max_distinct_4", "domain_id": dom, "field": "distinct_materials", "op": "<=", "value": 4, "severity": "hard_reject", "description": "distinct_materials <= 4"},),
        ),
        HumanFeedback(
            "fb1_ok", 1, dom, "verdict", ("c_clean",), human_approved=True,
            rationale="Approve clean 3-material manufacturable stack.",
        ),
        HumanFeedback(
            "fb2", 1, dom, "pairwise", ("c_clean", "c_unmfg"), preferred_candidate_id="c_clean",
            rationale="Prefer clean manufacturable stacks.",
        ),
    ]
    v0 = VerifierSnapshot("V0", 0, None)
    evolver = VerifierEvolver()
    r1 = evolver.evolve(v0, new_feedback=fb_r1, candidates=cands)
    assert r1.adopted and r1.new_consistency_after == 1.0
    v1 = r1.active_snapshot

    # Round 2 adds min_thick_nm >= 12.0 while preserving 100% consistency on prior fb_r1 (Consistency Ratchet!)
    fb_r2 = [
        HumanFeedback(
            "fb3", 2, dom, "critique", ("c_thin",), human_approved=False,
            rationale="Reject ultrathin fragile films with min_thick_nm < 12; require min_thick_nm >= 12.",
            extracted_rules=({"tier": "t2", "predicate_id": "min_thick_12", "domain_id": dom, "field": "min_thick_nm", "op": ">=", "value": 12.0, "severity": "hard_reject", "description": "min_thick_nm >= 12 nm"},),
        ),
    ]
    r2 = evolver.evolve(v1, new_feedback=fb_r2, prior_feedback=fb_r1, candidates=cands)
    assert r2.adopted and r2.prior_consistency_after == 1.0
    v2 = r2.active_snapshot

    # Conflicting noisy feedback contradicting prior approval of `c_clean` MUST be rejected by Ratchet!
    bad_fb = [
        HumanFeedback(
            "fb_bad", 3, dom, "critique", ("c_clean",), human_approved=False,
            rationale="Bogus rule rejecting c_clean.",
            extracted_rules=({"tier": "t2", "predicate_id": "bogus_reject_all", "domain_id": dom, "field": "distinct_materials", "op": "<=", "value": 1, "severity": "hard_reject", "description": "bogus"},),
        ),
    ]
    r_bad = evolver.evolve(v2, new_feedback=bad_fb, prior_feedback=fb_r1 + fb_r2, candidates=cands)
    assert r_bad.adopted is False and r_bad.active_snapshot.digest == v2.digest

    # Blind Mimic-Human: EvolvingVerifier V2 beats V0 and PromptJudge on boundary & compiled rules
    blind_cands = {
        "b_bad_mat": CandidateRecord("b_bad_mat", "tb", dom, {"distinct_materials": 5, "min_thick_nm": 18.0}, {"score": 0.85}, 0.85, perturbed_feasible=True),
        "b_bad_thin": CandidateRecord("b_bad_thin", "tb", dom, {"distinct_materials": 3, "min_thick_nm": 11.0}, {"score": 0.87}, 0.87, perturbed_feasible=True),
        "b_good": CandidateRecord("b_good", "tb", dom, {"distinct_materials": 3, "min_thick_nm": 16.0}, {"score": 0.83}, 0.83, perturbed_feasible=True),
    }
    blind_fb = [
        HumanFeedback("bf1", 3, dom, "verdict", ("b_bad_mat",), human_approved=False, rationale="5 > 4 distinct materials.", is_held_out_eval=True),
        HumanFeedback("bf2", 3, dom, "verdict", ("b_bad_thin",), human_approved=False, rationale="11 < 12 nm too thin.", is_held_out_eval=True),
        HumanFeedback("bf3", 3, dom, "verdict", ("b_good",), human_approved=True, rationale="Clean manufacturable.", is_held_out_eval=True),
        HumanFeedback("bf4", 3, dom, "pairwise", ("b_good", "b_bad_thin"), preferred_candidate_id="b_good", rationale="Clean beats fragile.", is_held_out_eval=True),
    ]
    pj = PromptJudgeVerifier()
    pj.ingest_feedback(fb_r1 + fb_r2)
    m_v0 = evaluate_mimic_human(v0, blind_fb, blind_cands)
    m_v2 = evaluate_mimic_human(v2, blind_fb, blind_cands)
    m_pj = evaluate_mimic_human(pj, blind_fb, blind_cands)
    assert m_v2.verdict_accuracy == 1.0 and m_v2.pairwise_agreement == 1.0
    assert m_v2.verdict_accuracy > m_v0.verdict_accuracy
    assert m_v2.verdict_accuracy >= m_pj.verdict_accuracy

    # Side Bonus exports (ModelJudgmentBench, DPO, SDPO, RLVR)
    all_c = {**cands, **blind_cands}
    mjb = export_model_judgment_bench(verifier_snapshot=v2, candidates=all_c, feedbacks=fb_r1 + fb_r2 + blind_fb, output_path=tmp_path / "mjb.json")
    dpo = export_dpo_distillation_pack(verifier_snapshot=v2, candidates=all_c, output_path=tmp_path / "dpo.jsonl")
    sdpo = export_sdpo_distillation_pack(verifier_snapshot=v2, candidates=all_c, output_path=tmp_path / "sdpo.jsonl")
    rlvr = make_rlvr_reward_fn(v2)
    assert mjb["num_items"] >= 4 and len(dpo) >= 1 and len(sdpo) >= 1
    assert rlvr(blind_cands["b_good"]) > rlvr(blind_cands["b_bad_mat"])
    assert EvolvingVerifier(v2).evaluate(blind_cands["b_good"]).passed is True
