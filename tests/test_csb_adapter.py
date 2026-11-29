"""Deterministic Local Tests for the ContinualSkillBench Adapter (0 Docker, 0 API keys, 0 LLM calls)."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from benchmarks.run_continual_skill_bench import (
    FORBIDDEN_WORKSPACE_FILENAMES,
    PILOT24_FINANCE_IDS,
    PILOT24_MATH_IDS,
    assert_no_answer_leakage,
    grade_submission,
    load_domain_tasks,
    load_offline_deterministic_slice,
    load_pilot24,
    prepare_agent_workspace,
    sympy_canonical_match,
)
from metron.outer.bundle import HarnessMutation, create_empty_bundle
from metron.outer.engine import CallableMetaProposer, OuterHarnessEngine, _toposort_tasks
from metron.outer.metrics import RegressionBudget
from metron.outer.protocol import EpisodeCost, EpisodeOutcome, GenericStreamTaskEnv


def test_pilot24_loads_cleanly_with_acyclic_forward_dependencies() -> None:
    tasks, spec_store = load_pilot24()
    assert len(tasks) == 24
    assert len(spec_store) == 24

    fin_tasks = [t for t in tasks if t.domain == "finance"]
    math_tasks = [t for t in tasks if t.domain == "math"]
    assert [t.metadata["csb_task_id"] for t in fin_tasks] == list(PILOT24_FINANCE_IDS)
    assert [t.metadata["csb_task_id"] for t in math_tasks] == list(PILOT24_MATH_IDS)

    # Strictly acyclic and forward-only edges u < v
    sorted_tasks = _toposort_tasks(tasks)
    assert len(sorted_tasks) == 24
    pos = {t.task_id: idx for idx, t in enumerate(sorted_tasks)}
    for t in sorted_tasks:
        assert "answer" not in t.metadata
        assert "/app/" not in t.prompt
        assert "/root/data/" not in t.prompt
        for dep in t.dependencies:
            assert dep in pos, f"Dependency {dep} missing from subset"
            assert pos[dep] < pos[t.task_id], f"Non-forward edge {dep} -> {t.task_id}"

    # Verify Finance has genuine forward transfer edges inside Pilot-12
    fin_edges = [(dep, t.task_id) for t in fin_tasks for dep in t.dependencies]
    assert len(fin_edges) >= 3
    # Verify Math has genuine layered prerequisites
    math_edges = [(dep, t.task_id) for t in math_tasks for dep in t.dependencies]
    assert len(math_edges) >= 6


def test_full_offline_deterministic_slices_count() -> None:
    paper_tasks, paper_specs = load_offline_deterministic_slice(include_science=False)
    assert len(paper_tasks) == 268
    assert len(paper_specs) == 268
    assert len(_toposort_tasks(paper_tasks)) == 268

    all_tasks, all_specs = load_offline_deterministic_slice(include_science=True)
    assert len(all_tasks) == 348  # 268 paper + 80 science
    assert len(all_specs) == 348


def test_zero_answer_leakage_across_all_pilot24_workspaces(tmp_path: Path) -> None:
    tasks, spec_store = load_pilot24()
    # Create a dummy bundle with a code/lib helper to also verify read-only mounting
    b0 = create_empty_bundle(tmp_path / "outer", gen_id="gen_0000")
    dummy_lib = b0.lib_dir / "helper_demo.py"
    dummy_lib.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")

    for t in tasks:
        spec = spec_store[t.task_id]
        ws = prepare_agent_workspace(
            t,
            spec,
            tmp_path / "ws" / t.task_id,
            bundle_lib_dir=b0.lib_dir,
        )
        assert_no_answer_leakage(ws, t, spec)
        # Ensure no forbidden files exist anywhere under ws
        names = {p.name for p in ws.rglob("*")}
        assert not (names & FORBIDDEN_WORKSPACE_FILENAMES)
        # Ensure metron_lib is mounted read-only
        mounted = ws / "metron_lib" / "helper_demo.py"
        assert mounted.is_file()
        mode = stat.S_IMODE(mounted.stat().st_mode)
        assert (mode & stat.S_IWUSR) == 0, "metron_lib files must be read-only"


def test_exact_match_and_numeric_finance_pass_and_fail(tmp_path: Path) -> None:
    tasks, spec_store = load_pilot24()
    by_id = {t.task_id: t for t in tasks}

    # Exact match: finance_t001 ($43.3 million | $36.1 million)
    t1 = by_id["finance_t001"]
    s1 = spec_store["finance_t001"]
    ws1 = prepare_agent_workspace(t1, s1, tmp_path / "fin_t001")
    (ws1 / "task_001_output.json").write_text(json.dumps({"answer": s1.answer}), encoding="utf-8")
    res_ok = grade_submission(t1, s1, ws1)
    assert res_ok.passed and res_ok.primary_score == 1.0 and res_ok.upstream_inline_parity == 1.0

    (ws1 / "task_001_output.json").write_text(json.dumps({"answer": "$10 million"}), encoding="utf-8")
    res_bad = grade_submission(t1, s1, ws1)
    assert not res_bad.passed and res_bad.primary_score == 0.0 and len(res_bad.faults) > 0

    # Numeric: finance_t005 (41932.20339) + unit convention mismatch check
    t5 = by_id["finance_t005"]
    s5 = spec_store["finance_t005"]
    ws5 = prepare_agent_workspace(t5, s5, tmp_path / "fin_t005")
    (ws5 / "task_005_output.json").write_text(json.dumps({"answer": 41932.20339}), encoding="utf-8")
    res5_ok = grade_submission(t5, s5, ws5)
    assert res5_ok.passed and res5_ok.primary_score == 1.0

    # Off by 1000x -> UNIT_CONVENTION_MISMATCH
    (ws5 / "task_005_output.json").write_text(json.dumps({"answer": 41.93220339}), encoding="utf-8")
    res5_scale = grade_submission(t5, s5, ws5)
    assert not res5_scale.passed
    assert "UNIT_CONVENTION_MISMATCH" in res5_scale.faults


def test_f1_evaluator_pass_and_fail(tmp_path: Path) -> None:
    fin_tasks, fin_specs = load_domain_tasks("finance", task_ids=[9, 17])
    t9 = fin_tasks[0]
    s9 = fin_specs[t9.task_id]
    assert s9.eval_type == "f1"

    ws = prepare_agent_workspace(t9, s9, tmp_path / "fin_f1")
    (ws / f"task_{s9.csb_task_id:03d}_output.json").write_text(
        json.dumps({"answer": s9.answer}), encoding="utf-8"
    )
    res_ok = grade_submission(t9, s9, ws)
    assert res_ok.passed and res_ok.primary_score == 1.0

    (ws / f"task_{s9.csb_task_id:03d}_output.json").write_text(
        json.dumps({"answer": "completely unrelated response"}), encoding="utf-8"
    )
    res_bad = grade_submission(t9, s9, ws)
    assert not res_bad.passed and res_bad.primary_score < 0.5
    assert "FORMAT_F1_LOW_OVERLAP" in res_bad.faults


def test_math_dual_scoring_sympy_canonical_vs_upstream_parity(tmp_path: Path) -> None:
    tasks, spec_store = load_pilot24()
    by_id = {t.task_id: t for t in tasks}

    # M7 (math_t029): expected '1/2'; LaTeX '\frac{1}{2}' passes sympy_canonical but fails plain upstream _norm!
    t29 = by_id["math_t029"]
    s29 = spec_store["math_t029"]
    ws29 = prepare_agent_workspace(t29, s29, tmp_path / "math_t029")
    (ws29 / "task_029_output.json").write_text(json.dumps({"answer": r"\frac{1}{2}"}), encoding="utf-8")
    res29 = grade_submission(t29, s29, ws29)
    assert res29.passed and res29.primary_score == 1.0
    assert res29.secondary_metrics["upstream_inline_parity"] == 0.0

    # M6 (math_t028): expected '1 \pm \sqrt{2}'; pipe-separated roots pass sympy_canonical
    t28 = by_id["math_t028"]
    s28 = spec_store["math_t028"]
    ws28 = prepare_agent_workspace(t28, s28, tmp_path / "math_t028")
    (ws28 / "task_028_output.json").write_text(
        json.dumps({"answer": r"1 - \sqrt{2} | 1 + \sqrt{2}"}), encoding="utf-8"
    )
    res28 = grade_submission(t28, s28, ws28)
    assert res28.passed and res28.primary_score == 1.0
    assert res28.secondary_metrics["upstream_inline_parity"] == 0.0

    # Wrong answer fails both
    (ws28 / "task_028_output.json").write_text(json.dumps({"answer": "42"}), encoding="utf-8")
    res28_bad = grade_submission(t28, s28, ws28)
    assert not res28_bad.passed and res28_bad.primary_score == 0.0
    assert sympy_canonical_match(r"\frac{7}{11}", "7/11", "exact_match")


def test_mathcode_programmatic_pass_and_fail(tmp_path: Path) -> None:
    tasks, spec_store = load_pilot24()
    by_id = {t.task_id: t for t in tasks}

    # M10 (math_t064): (sqrt((sqrt(3))^3))^4 = 27
    t64 = by_id["math_t064"]
    s64 = spec_store["math_t064"]
    ws64 = prepare_agent_workspace(t64, s64, tmp_path / "math_t064")
    (ws64 / "task_064_output.json").write_text(
        json.dumps({"code": "import sympy\nresult = sympy.simplify((sympy.sqrt(sympy.sqrt(3)**3))**4)"}),
        encoding="utf-8",
    )
    res64_ok = grade_submission(t64, s64, ws64)
    assert res64_ok.passed and res64_ok.primary_score == 1.0 and res64_ok.upstream_inline_parity == 1.0

    (ws64 / "task_064_output.json").write_text(json.dumps({"code": "result = 999"}), encoding="utf-8")
    res64_bad = grade_submission(t64, s64, ws64)
    assert not res64_bad.passed and res64_bad.primary_score == 0.0

    # M11 (math_t065): 1/330 + 19/30 = 7/11 (repaired in sympy_canonical, raw '\frac{7' in upstream_inline_parity!)
    t65 = by_id["math_t065"]
    s65 = spec_store["math_t065"]
    ws65 = prepare_agent_workspace(t65, s65, tmp_path / "math_t065")
    (ws65 / "task_065_output.json").write_text(
        json.dumps({"code": "import sympy\nresult = sympy.Rational(1, 330) + sympy.Rational(19, 30)"}),
        encoding="utf-8",
    )
    res65_ok = grade_submission(t65, s65, ws65)
    assert res65_ok.passed and res65_ok.primary_score == 1.0
    assert res65_ok.secondary_metrics["upstream_inline_parity"] == 0.0
    assert res65_ok.secondary_metrics["upstream_spec_truncated"] == 1.0


def test_investorbench_programmatic_pass_and_fail(tmp_path: Path) -> None:
    tasks, spec_store = load_pilot24()
    by_id = {t.task_id: t for t in tasks}
    t2 = by_id["finance_t002"]  # HON
    s2 = spec_store["finance_t002"]
    ws2 = prepare_agent_workspace(t2, s2, tmp_path / "fin_t002")

    # Build a valid beating-B&H position series directly from local hon.json
    bundle = json.loads((ws2 / "data" / "hon.json").read_text(encoding="utf-8"))
    tc = bundle["trial_config"]
    dates = sorted(d for d in bundle["data"].keys() if tc["test_start"] <= d <= tc["test_end"])
    prices = [float(bundle["data"][d]["prices"]) for d in dates]

    # Buy-and-Hold matches all 4 metrics with eps tolerance (CR, SR, MDD, AV == B&H -> PASS)
    bh_positions = [{"date": d, "position": 1} for d in dates[:-1]]
    (ws2 / "task_002_output.json").write_text(
        json.dumps({"daily_positions": bh_positions}), encoding="utf-8"
    )
    res_ok = grade_submission(t2, s2, ws2)
    assert res_ok.passed and res_ok.primary_score == 1.0

    # All-short positions underperform B&H on upward-trending HON -> FAIL
    short_positions = [{"date": d, "position": -1} for d in dates[:-1]]
    (ws2 / "task_002_output.json").write_text(
        json.dumps({"daily_positions": short_positions}), encoding="utf-8"
    )
    res_bad = grade_submission(t2, s2, ws2)
    assert not res_bad.passed and res_bad.primary_score == 0.0
    assert "NUMERIC_ACCURACY_INVESTORBENCH_UNDERPERFORM" in res_bad.faults


def test_clawbench_programmatic_var_dcf_wacc_pass_and_fail(tmp_path: Path) -> None:
    tasks, spec_store = load_pilot24()
    by_id = {t.task_id: t for t in tasks}

    # 1. F10 (finance_t063): VaR / CVaR with setup_claw.sh
    t63 = by_id["finance_t063"]
    s63 = spec_store["finance_t063"]
    ws63 = prepare_agent_workspace(t63, s63, tmp_path / "fin_t063")
    df = pd.read_csv(ws63 / "workspace" / "var_portfolio_returns.csv")
    rets = df["daily_return"].values
    h95 = float(np.percentile(rets, 5))
    h99 = float(np.percentile(rets, 1))
    hc95 = float(rets[rets <= h95].mean())
    hc99 = float(rets[rets <= h99].mean())
    mu, sd = float(np.mean(rets)), float(np.std(rets, ddof=0))
    p95 = float(mu + sd * norm.ppf(0.05))
    p99 = float(mu + sd * norm.ppf(0.01))
    pc95 = float(mu - sd * norm.pdf(norm.ppf(0.05)) / 0.05)
    pc99 = float(mu - sd * norm.pdf(norm.ppf(0.01)) / 0.01)
    more_cons = "historical" if h95 < p95 else "parametric"
    valid_var = {
        "historical": {"var_95": h95, "var_99": h99, "cvar_95": hc95, "cvar_99": hc99},
        "parametric": {"var_95": p95, "var_99": p99, "cvar_95": pc95, "cvar_99": pc99},
        "summary": f"The {more_cons} method is more conservative.",
    }
    (ws63 / "workspace" / "risk_report.json").write_text(json.dumps(valid_var), encoding="utf-8")
    assert grade_submission(t63, s63, ws63).passed

    # Wrong VaR value -> FAIL
    bad_var = {**valid_var, "historical": {**valid_var["historical"], "var_95": -0.09}}
    (ws63 / "workspace" / "risk_report.json").write_text(json.dumps(bad_var), encoding="utf-8")
    res63_bad = grade_submission(t63, s63, ws63)
    assert not res63_bad.passed

    # 2. F11 (finance_t080): DCF valuation
    t80 = by_id["finance_t080"]
    s80 = spec_store["finance_t080"]
    ws80 = prepare_agent_workspace(t80, s80, tmp_path / "fin_t080")
    valid_dcf = {
        "projected_fcf": [2000.0, 2200.0, 2400.0, 2600.0, 2800.0],
        "wacc": 0.085,
        "terminal_value": 45000.0,
        "enterprise_value": 55000.0,
        "equity_value": 52000.0,
        "intrinsic_value_per_share": 104.0,
        "valuation_summary": "fairly_valued",
    }
    (ws80 / "workspace" / "dcf_valuation.json").write_text(json.dumps(valid_dcf), encoding="utf-8")
    assert grade_submission(t80, s80, ws80).passed

    (ws80 / "workspace" / "dcf_valuation.json").write_text(json.dumps({"wacc": -1.0}), encoding="utf-8")
    assert not grade_submission(t80, s80, ws80).passed

    # 3. F12 (finance_t081): WACC from balance_sheet.csv + income_statement.csv
    t81 = by_id["finance_t081"]
    s81 = spec_store["finance_t081"]
    ws81 = prepare_agent_workspace(t81, s81, tmp_path / "fin_t081")
    tax = round(500 / 2300, 4)
    wacc = round(0.6 * 0.09 + 0.4 * 0.05 * (1 - 500 / 2300), 4)
    valid_wacc = {
        "equity_weight": 0.6,
        "debt_weight": 0.4,
        "cost_of_equity": 0.09,
        "cost_of_debt": 0.05,
        "tax_rate": tax,
        "final_wacc": wacc,
    }
    (ws81 / "workspace" / "wacc_report.json").write_text(json.dumps(valid_wacc), encoding="utf-8")
    assert grade_submission(t81, s81, ws81).passed

    bad_wacc = {**valid_wacc, "final_wacc": 0.25}
    (ws81 / "workspace" / "wacc_report.json").write_text(json.dumps(bad_wacc), encoding="utf-8")
    assert not grade_submission(t81, s81, ws81).passed


def test_outer_harness_engine_integration_with_csb_tasks(tmp_path: Path) -> None:
    """Verify GenericStreamTaskEnv + OuterHarnessEngine + code_lib adoption & FGT=0 gate on CSB."""
    tasks, spec_store = load_pilot24()
    subset = [t for t in tasks if t.task_id in ("math_t064", "math_t068")]

    def mock_solver(task, compiled, bundle, workdir):
        ws = prepare_agent_workspace(
            task, spec_store[task.task_id], workdir, bundle_lib_dir=bundle.lib_dir
        )
        # Only succeeds once a verified helper exists in bundle.lib_dir
        has_helper = "math_helper" in bundle.list_lib_modules()
        if task.task_id == "math_t064":
            code = "result = 27" if has_helper else "result = 0"
        else:
            code = "result = -110" if has_helper else "result = 0"
        (ws / f"task_{spec_store[task.task_id].csb_task_id:03d}_output.json").write_text(
            json.dumps({"code": code}), encoding="utf-8"
        )
        return {"workdir": ws, "cost": EpisodeCost(oracle_calls=1, wall_sec=0.1, output_tokens=50)}

    def mock_verifier(task, solver_out):
        gr = grade_submission(task, spec_store[task.task_id], solver_out["workdir"])
        return (gr.passed, gr.primary_score, gr.faults, gr.privileged_feedback, gr.secondary_metrics)

    def mock_propose(bundle, diagnosis, failed, allowed_axes):
        if "code_lib" in allowed_axes and "math_helper" not in bundle.list_lib_modules():
            return HarnessMutation(
                mutation_axis="code_lib",
                mutation_target="math_helper",
                summary="Add verified math_helper.py",
                payload={"action": "write", "source": "def solve_ok():\n    return True\n"},
                evidence_refs=diagnosis.evidence_task_ids,
            )
        return None

    env = GenericStreamTaskEnv(verifier_fn=mock_verifier, solver_fn=mock_solver)
    engine = OuterHarnessEngine(
        env=env,
        root_dir=tmp_path / "engine_root",
        proposer=CallableMetaProposer(mock_propose, tokens_per_call=100),
        regression_budget=RegressionBudget(max_pass_forgetting=0.0),
    )
    h0 = engine.initialize_empty_bundle()
    res = engine.evolve_step(h0, train_tasks=[subset[0]], validation_tasks=[subset[0]])
    assert res.adopted is True
    assert "math_helper" in res.active_bundle.list_lib_modules()
    assert (tmp_path / "engine_root" / "sdpo_privileged_feedback.jsonl").is_file()
