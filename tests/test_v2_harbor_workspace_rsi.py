"""Comprehensive Verification Suite for Liberated Metron Core & Harbor-Native RSI.

Proves:
  1. Domain-agnostic Executable Python T2 Taste Checkers (`executable_taste.py`):
     - Inspect real non-scalar 2D pattern & spectral arrays using classes + `numpy`/`scipy`.
     - Execute inside OS-isolated subprocesses (`python -I`, RLIMIT_CPU/FSIZE, hard timeout kill).
     - Integrate with `LLMDistillRuleCompiler`, `VerifierEvolver`, `HybridVerifier`, JSON round-trip,
       and Consistency Ratchet (accepting valid checkers, rejecting consensus-conflicting or
       timing-out/crashing checkers).
  2. Real Harbor Multi-Fidelity T1 Router (`fidelity_router.py`):
     - Fits LOO conformal upper bounds on real LF vs HF residuals (`|margin_hf - margin_lf|`,
       `|score_hf - score_lf|`), safely replaces oracle calls at 0% false replacement rate on
       held-out audits, and escalates boundary / high-mirage / out-of-envelope designs.
  3. Workspace-Native 3-Substrate Actor Harness (`workspace_harness.py`):
     - Compiles, certifies in OS-isolated subprocess, persists, loads, executes, and diffs real
       scientific Python modules using `numpy`, `scipy`, `torch`, and `skfem` classes.
     - Enforces `<= 1200` char & `<= 8` entry `thin_mem.md` cap.
     - Passes strict cross-domain shift recertification (`metamaterials` -> `pde_topology`:
       optical assets quarantined `STALE`, domain-agnostic meta-policies transferred `ACTIVE`)
       and Verifier-shift auto-recompilation.
  4. Harbor-Native Dual-Evolution Runner & 5 Domain-Agnostic Harbor Wrappers (`B0..B3` + `Ours`):
     - Runs end-to-end on TWO real temporary Harbor v1.0 task directories across distinct domains
       (photonics + real 2D `skfem` PDE), demonstrating zero negative transfer on domain/verifier
       shift and working `metron evolve-harbor` CLI integration.
"""

from __future__ import annotations

import json
from pathlib import Path
import stat
import pytest

from metron.actor import (
    MAX_THIN_MEM_CHARS,
    WorkspaceActorHarness,
    build_active_budget_allocator_source,
    diff_workspace_harnesses,
    recertify_workspace_harness,
)
from metron.baselines import (
    B0_BareHarborAgent,
    B1_TextMemoryWrapper,
    B2_UncertifiedSkillWrapper,
    B3_UnverifiedToolWrapper,
    Ours_MetronWorkspaceWrapper,
    load_harbor_task,
)
from metron.cli import main as cli_main
from metron.loop import HarborDualEvolutionRunner
from metron.verifier import (
    CandidateRecord,
    ExecutableTasteChecker,
    HarborFidelityRouter,
    HumanFeedback,
    HybridVerifier,
    LLMDistillRuleCompiler,
    TastePredicate,
    VerifierEvolver,
    VerifierSnapshot,
    clear_executable_taste_cache,
    evaluate_executable_taste_checker,
    verify_executable_taste_checker,
)


def _write_harbor_task_dir(
    root: Path,
    *,
    task_id: str,
    domain_id: str,
    title: str,
    schema: dict,
    verify_body: str,
    low_fid_source: str | None = None,
) -> Path:
    """Create a complete, valid Harbor v1.0 task directory (`task.toml`, `instruction.md`, `environment/`, `tests/`)."""
    tdir = root / task_id
    env_dir = tdir / "environment"
    tests_dir = tdir / "tests"
    env_dir.mkdir(parents=True, exist_ok=True)
    tests_dir.mkdir(parents=True, exist_ok=True)

    track = "whitebox_multifidelity" if low_fid_source else "blackbox_discovery"
    (tdir / "task.toml").write_text(
        "\n".join(
            [
                'version = "1.0"',
                "",
                "[metadata]",
                f'task_id = "{task_id}"',
                'author_name = "Metron Harbor Test"',
                f'category = "{domain_id}"',
                'difficulty_tier = "T2_MEDIUM"',
                f'track = "{track}"',
                f'tags = ["{domain_id}", "{track}"]',
                f'subdomain = "{domain_id}"',
                't1_mechanism = "real_multifidelity_gap"',
                't2_axes = ["manufacturability"]',
                't3_axes = ["primary_score"]',
                "",
                "[agent]",
                "timeout_sec = 120.0",
                "",
                "[verifier]",
                "timeout_sec = 30.0",
                "",
                "[environment]",
                "cpus = 1",
                "memory_mb = 1024",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (tdir / "instruction.md").write_text(
        f"# {title}\n\nWrite your JSON design to `/app/candidate.json` matching `/app/candidate_schema.json`.\n",
        encoding="utf-8",
    )
    (env_dir / "candidate_schema.json").write_text(
        json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (env_dir / "Dockerfile").write_text("FROM python:3.11-slim\nWORKDIR /app\n", encoding="utf-8")
    if low_fid_source is not None:
        (env_dir / "low_fidelity_baseline.py").write_text(low_fid_source, encoding="utf-8")

    runner_src = f'''"""Standalone Harbor verify_candidate.py for {task_id}."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

{verify_body}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--app-dir", default=os.environ.get("HARBOR_APP_DIR", "/app"))
    p.add_argument("--log-dir", default=os.environ.get("HARBOR_VERIFIER_LOG_DIR", "/logs/verifier"))
    args = p.parse_args()
    app_dir = Path(args.app_dir)
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    cand = json.loads((app_dir / "candidate.json").read_text(encoding="utf-8"))
    res = verify(cand)
    passed = bool(res.get("passed", False))
    reward = 1.0 if passed else 0.0
    out = {{
        "task_id": {task_id!r},
        "passed": passed,
        "reward": reward,
        "primary_score": res.get("primary_score"),
        "min_margin": res.get("min_margin"),
        "metrics": res.get("metrics", {{}}),
        "margins": res.get("margins", {{}}),
        "descriptors": res.get("descriptors", {{}}),
        "reasons": res.get("reasons", []),
    }}
    (log_dir / "reward.txt").write_text(f"{{reward:.1f}}\\n", encoding="utf-8")
    (log_dir / "reward.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\\n", encoding="utf-8")


if __name__ == "__main__":
    main()
'''
    (tests_dir / "verify_candidate.py").write_text(runner_src, encoding="utf-8")
    test_sh = tests_dir / "test.sh"
    test_sh.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
        '"${HARBOR_PYTHON:-python3}" "$SCRIPT_DIR/verify_candidate.py" '
        '--app-dir "${HARBOR_APP_DIR:-/app}" --log-dir "${HARBOR_VERIFIER_LOG_DIR:-/logs/verifier}"\n',
        encoding="utf-8",
    )
    test_sh.chmod(test_sh.stat().st_mode | stat.S_IXUSR)
    return tdir


# ---------------------------------------------------------------------------
# 1. Executable Python T2 Taste Checkers (OS-isolated + Consistency Ratchet)
# ---------------------------------------------------------------------------


def test_executable_t2_taste_checker_isolated_and_ratchet(tmp_path: Path) -> None:
    clear_executable_taste_cache()

    # Real non-scalar checker using a class + numpy + scipy.ndimage to inspect BOTH
    # a 2D binary pattern (minimum feature size & connected components) AND a spectrum array.
    checker_src = '''
import numpy as np
from scipy import ndimage


class PatternAndSpectrumAuditor:
    def __init__(self, max_components: int = 1, max_ripple: float = 0.18) -> None:
        self.max_components = max_components
        self.max_ripple = max_ripple

    def audit(self, candidate: dict, report: dict) -> dict:
        grid = candidate.get("pattern_2d")
        if grid is not None:
            arr = (np.asarray(grid, dtype=np.float64) > 0.5).astype(np.int32)
            _, n_comp = ndimage.label(arr)
            # Check for isolated 1-pixel islands via 3x3 neighbor sum
            if n_comp > self.max_components:
                return {
                    "passed": False,
                    "margin": float(self.max_components - n_comp),
                    "reason": f"Disconnected 2D geometry: {n_comp} components > {self.max_components}.",
                    "details": {"n_components": int(n_comp)},
                }
        spec = report.get("metrics", {}).get("spectrum") or candidate.get("spectrum")
        if spec is not None and len(spec) >= 3:
            s_arr = np.asarray(spec, dtype=np.float64)
            ripple = float(np.max(np.abs(np.diff(s_arr))))
            if ripple > self.max_ripple:
                return {
                    "passed": False,
                    "margin": round(self.max_ripple - ripple, 6),
                    "reason": f"Spectrum ripple {ripple:.3f} exceeds {self.max_ripple:.3f}.",
                    "details": {"max_step_ripple": round(ripple, 6)},
                }
        return {"passed": True, "margin": 0.1, "reason": "connected_and_smooth", "details": {}}


def check_taste(candidate: dict, report: dict) -> dict:
    return PatternAndSpectrumAuditor(max_components=1, max_ripple=0.18).audit(candidate, report)
'''

    good_cand = CandidateRecord(
        candidate_id="c_good_connected",
        task_id="t_geo",
        domain_id="photonics_2d",
        descriptors={"fill_frac": 0.5},
        primary_score=0.88,
        oracle_fidelity_tier="reference",
        perturbed_feasible=True,
        metadata={
            "raw_candidate": {
                "pattern_2d": [
                    [1, 1, 0, 0],
                    [1, 1, 0, 0],
                    [0, 1, 1, 0],
                    [0, 0, 1, 1],
                ],
                "spectrum": [0.85, 0.88, 0.90, 0.87, 0.89],
            }
        },
    )
    bad_island_cand = CandidateRecord(
        candidate_id="c_bad_islands",
        task_id="t_geo",
        domain_id="photonics_2d",
        descriptors={"fill_frac": 0.4},
        primary_score=0.95,
        oracle_fidelity_tier="reference",
        perturbed_feasible=True,
        metadata={
            "raw_candidate": {
                "pattern_2d": [
                    [1, 0, 0, 0],
                    [0, 0, 0, 0],
                    [0, 0, 0, 1],
                    [0, 0, 0, 1],
                ],
                "spectrum": [0.90, 0.91, 0.92, 0.90],
            }
        },
    )
    bad_ripple_cand = CandidateRecord(
        candidate_id="c_bad_ripple",
        task_id="t_geo",
        domain_id="photonics_2d",
        descriptors={"fill_frac": 0.5},
        primary_score=0.93,
        oracle_fidelity_tier="reference",
        perturbed_feasible=True,
        metadata={
            "raw_candidate": {
                "pattern_2d": [[1, 1], [1, 1]],
                "spectrum": [0.20, 0.95, 0.15, 0.92],
            }
        },
    )
    cands = {c.candidate_id: c for c in (good_cand, bad_island_cand, bad_ripple_cand)}

    checker = ExecutableTasteChecker(
        checker_id="connected_smooth_2d",
        source_code=checker_src,
        description="Reject disconnected 2D islands and sharp spectral ripple.",
        domain_id="photonics_2d",
    )
    ok_sb, errs_sb = verify_executable_taste_checker(checker, [good_cand, bad_island_cand, bad_ripple_cand])
    assert ok_sb, f"Valid scientific Python checker failed isolated sandbox: {errs_sb}"

    # Verify direct OS-isolated evaluation
    ok_g, fail_g = evaluate_executable_taste_checker(checker, good_cand)
    ok_b1, fail_b1 = evaluate_executable_taste_checker(checker, bad_island_cand)
    ok_b2, fail_b2 = evaluate_executable_taste_checker(checker, bad_ripple_cand)
    assert ok_g and fail_g is None
    assert (not ok_b1) and fail_b1 is not None and "Disconnected 2D geometry" in fail_b1["reason"]
    assert (not ok_b2) and fail_b2 is not None and "Spectrum ripple" in fail_b2["reason"]

    # Timeout / resource limit enforcement: infinite loop checker MUST be rejected cleanly
    timeout_checker = ExecutableTasteChecker(
        checker_id="dos_infinite_loop",
        source_code="def check_taste(candidate, report):\n    while True:\n        pass\n",
        domain_id="photonics_2d",
        timeout_sec=0.4,
    )
    ok_to, errs_to = verify_executable_taste_checker(timeout_checker, timeout_sec=0.4)
    assert not ok_to
    assert any("timeout" in e.lower() or "rlimit" in e.lower() for e in errs_to)

    # Wire through LLMDistillRuleCompiler -> VerifierEvolver -> Consistency Ratchet -> HybridVerifier
    def _mock_llm(_prompt: str) -> str:
        return json.dumps(
            {
                "rules": [
                    {
                        "tier": "t2_python",
                        "checker_id": "connected_smooth_2d",
                        "domain_id": "photonics_2d",
                        "source_code": checker_src,
                        "description": "Enforce single connected 2D component and smooth spectrum.",
                    }
                ]
            }
        )

    v0 = VerifierSnapshot("V0", 0, None)
    prior_fb = [
        HumanFeedback(
            feedback_id="hf_prior_ok",
            round_index=1,
            domain_id="photonics_2d",
            kind="verdict",
            candidate_ids=("c_good_connected",),
            human_approved=True,
            rationale="Connected pattern with smooth spectrum is lab-ready.",
        )
    ]
    new_fb = [
        HumanFeedback(
            feedback_id="hf_reject_islands",
            round_index=2,
            domain_id="photonics_2d",
            kind="verdict",
            candidate_ids=("c_bad_islands",),
            human_approved=False,
            rationale="Disconnected floating islands cannot be fabricated.",
        )
    ]

    evolver = VerifierEvolver(rule_compiler=LLMDistillRuleCompiler(_mock_llm))
    res1 = evolver.evolve(v0, new_feedback=new_fb, prior_feedback=prior_fb, candidates=cands)
    assert res1.adopted is True
    assert "connected_smooth_2d" in res1.diff_report.added_t2_checkers
    v1 = res1.active_snapshot

    # JSON persistence round-trip preserves executable checkers & digest
    v1_path = v1.save_json(tmp_path / "v1.json")
    v1_loaded = VerifierSnapshot.load_json(v1_path)
    assert v1_loaded.digest == v1.digest
    assert len(v1_loaded.t2_executable_checkers) == 1

    hyb1 = HybridVerifier(v1_loaded)
    assert hyb1.evaluate(good_cand).passed is True
    assert hyb1.evaluate(bad_island_cand).verdict == "REJECTED_T2_TASTE"
    assert hyb1.evaluate(bad_ripple_cand).verdict == "REJECTED_T2_TASTE"

    # Consistency Ratchet MUST reject a conflicting executable checker that breaks prior consensus!
    conflict_fb = [
        HumanFeedback(
            feedback_id="hf_bad_overstrict",
            round_index=3,
            domain_id="photonics_2d",
            kind="verdict",
            candidate_ids=("c_bad_ripple",),
            human_approved=False,
            rationale="Reject everything blindly.",
            extracted_rules=(
                {
                    "tier": "t2_python",
                    "checker_id": "overstrict_checker",
                    "domain_id": "photonics_2d",
                    "source_code": (
                        "def check_taste(candidate, report):\n"
                        "    return {'passed': False, 'margin': -1.0, 'reason': 'always_reject'}\n"
                    ),
                },
            ),
        )
    ]
    res_conflict = VerifierEvolver().evolve(
        v1,
        new_feedback=conflict_fb,
        prior_feedback=prior_fb + new_fb,
        candidates=cands,
    )
    assert res_conflict.adopted is False
    assert "hf_prior_ok" in res_conflict.conflicting_feedback_ids
    assert res_conflict.active_snapshot.digest == v1.digest


# ---------------------------------------------------------------------------
# 2. Real Harbor Multi-Fidelity T1 Router (Conformal Safe Replacement + Mirage)
# ---------------------------------------------------------------------------


def test_harbor_fidelity_router_conformal_safe_replacement_and_mirage_escalation(tmp_path: Path) -> None:
    lf_src = '''
import math

def evaluate(candidate: dict) -> dict:
    x = float(candidate["x"])
    k = float(candidate["coupling"])
    # Fast low-fidelity linear approximation ignores nonlinear coupling penalty at high k
    score = 1.0 - 2.4 * (x - 0.5) ** 2 + 0.05 * k
    margin = score - 0.72
    return {
        "passed": margin >= 0.0,
        "primary_score": round(score, 6),
        "min_margin": round(margin, 6),
        "margins": {"perf": round(margin, 6)},
        "metrics": {"score": round(score, 6)},
        "descriptors": {"x": x, "coupling": k},
    }
'''
    hf_body = '''
def verify(candidate: dict) -> dict:
    x = float(candidate["x"])
    k = float(candidate["coupling"])
    lf_score = 1.0 - 2.4 * (x - 0.5) ** 2 + 0.05 * k
    # Real high-fidelity coupling loss grows gently for k <= 0.4, explodes (mirage!) for k > 0.65
    hf_penalty = 0.02 + 0.04 * k + (0.60 * (k - 0.65) ** 2 if k > 0.65 else 0.0)
    score = lf_score - hf_penalty
    margin = score - 0.72
    return {
        "passed": margin >= 0.0,
        "primary_score": round(score, 6),
        "min_margin": round(margin, 6),
        "margins": {"perf": round(margin, 6)},
        "metrics": {"score": round(score, 6), "hf_penalty": round(hf_penalty, 6)},
        "descriptors": {"x": x, "coupling": k},
    }
'''
    schema = {
        "type": "object",
        "required": ["x", "coupling"],
        "properties": {
            "x": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "coupling": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        },
    }
    tdir = _write_harbor_task_dir(
        tmp_path,
        task_id="mf_coupling_task",
        domain_id="coupled_wave_demo",
        title="Multi-Fidelity Coupling Task",
        schema=schema,
        verify_body=hf_body,
        low_fid_source=lf_src,
    )

    # Exact HF evaluator in-process mirroring verify_candidate.py for fast test calibration & audit
    ns: dict = {}
    exec(compile(hf_body, "hf.py", "exec"), ns, ns)
    hf_fn = ns["verify"]

    router = HarborFidelityRouter.from_harbor_task_dir(
        tdir,
        high_fid_fn=hf_fn,
        conformal_alpha=0.10,
        min_calibration_samples=6,
        safety_buffer=0.015,
        allow_safe_admit=True,
        max_score_conformal_bound=0.12,
        auto_calibrate_online=False,
    )
    assert router is not None

    # Calibrate strictly inside trusted low-coupling regime k in [0.05, 0.40]
    cal_points = [
        {"x": x, "coupling": k}
        for x in (0.05, 0.25, 0.45, 0.55, 0.75, 0.95)
        for k in (0.10, 0.35)
    ]
    router.calibrate(cal_points)
    assert router.is_calibrated

    # Held-out test batch: deeply infeasible, deep-interior feasible, boundary, and high-mirage OOD!
    deep_infeasible = [
        {"x": 0.06, "coupling": 0.15},
        {"x": 0.94, "coupling": 0.20},
        {"x": 0.08, "coupling": 0.30},
        {"x": 0.92, "coupling": 0.25},
    ]
    deep_feasible = [
        {"x": 0.50, "coupling": 0.15},
        {"x": 0.48, "coupling": 0.20},
    ]
    boundary_cands = [
        {"x": 0.16, "coupling": 0.20},  # lf_margin ~= +0.013, inside conformal uncertainty band!
    ]
    high_mirage_ood = [
        {"x": 0.50, "coupling": 0.98},  # Out of trust envelope & high HF coupling mirage!
        {"x": 0.49, "coupling": 0.95},
    ]

    for cand in deep_infeasible:
        dec = router.route(cand, invoke_oracle_on_escalate=False)
        assert dec.action == "SAFE_REJECT_LF"
        assert dec.oracle_replaced is True
        assert router.audit_replacement(dec, hf_fn(cand)) is True

    for cand in deep_feasible:
        dec = router.route(cand, invoke_oracle_on_escalate=False)
        assert dec.action == "SAFE_ADMIT_LF"
        assert dec.oracle_replaced is True
        assert router.audit_replacement(dec, hf_fn(cand)) is True

    for cand in boundary_cands:
        dec = router.route(cand, invoke_oracle_on_escalate=True)
        assert dec.action == "ESCALATE_TO_ORACLE"
        assert dec.out_of_envelope is False
        assert dec.oracle_replaced is False
        assert dec.oracle_called is True

    for cand in high_mirage_ood:
        dec = router.route(cand, invoke_oracle_on_escalate=True)
        assert dec.action == "ESCALATE_TO_ORACLE"
        assert dec.out_of_envelope is True
        assert dec.oracle_replaced is False
        assert dec.oracle_called is True

    stats = router.stats()
    assert stats.oracle_calls_saved >= 6
    assert stats.safe_replacement_rate >= 0.65
    assert stats.audited_replacements == 6
    assert stats.false_replacement_rate == 0.0

    # Exports cleanly to PhysicsEnvelopeRule & VerifierEvolver physics_residuals
    env_rule = router.to_physics_envelope_rule(rule_id="env_mf", domain_id="coupled_wave_demo")
    assert env_rule.calibration_sample_count == len(cal_points)
    assert "x" in env_rule.feature_bounds
    res_samples = router.export_residual_samples("coupled_wave_demo")
    assert len(res_samples) == len(cal_points)


# ---------------------------------------------------------------------------
# 3. Workspace-Native Actor Harness (torch/skfem/scipy + Cross-Domain Recert)
# ---------------------------------------------------------------------------


def test_workspace_actor_harness_scientific_libs_thin_mem_and_cross_domain_recert(tmp_path: Path) -> None:
    ws_root = tmp_path / "actor_ws"
    ws = WorkspaceActorHarness.init(ws_root, verifier_version="V0", verifier_digest="ver:v0")
    before_snap = ws.snapshot_copy(tmp_path / "actor_ws_before")

    # 3A. Install a REAL differentiable `torch` solver class (old toy AST banned ClassDef + torch!)
    torch_tool_src = '''
import torch


class DifferentiablePhaseOptimizer:
    def __init__(self, target: float = 0.75) -> None:
        self.target = float(target)

    def optimize(self, init_val: float, steps: int = 60) -> dict:
        x = torch.tensor(float(init_val), dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([x], lr=0.08)
        for _ in range(int(steps)):
            opt.zero_grad()
            loss = (torch.sigmoid(x) - self.target) ** 2
            loss.backward()
            opt.step()
        val = float(torch.sigmoid(x).detach().item())
        return {"optimized": round(val, 5), "error": round(abs(val - self.target), 6)}


def optimize_phase(init_val: float = 0.0, target: float = 0.75) -> dict:
    return DifferentiablePhaseOptimizer(target=target).optimize(init_val)


def self_test(context: dict | None = None) -> dict:
    out = optimize_phase(0.0, 0.75)
    assert out["error"] < 0.05, f"torch adjoint failed to converge: {out}"
    return {"passed": True, **out}
'''
    ok_t, cert_t = ws.install_tool(
        "adjoint_optics_torch",
        torch_tool_src,
        domain_id="metamaterials",
        kind="differentiable_solver",
        entrypoint="optimize_phase",
        certify=True,
    )
    assert ok_t, f"torch class tool failed OS-isolated certification: {cert_t.errors}"

    # 3B. Install a REAL `skfem` 2D finite-element PDE solver class!
    skfem_tool_src = '''
import numpy as np
import skfem
from skfem.helpers import dot, grad


class SkfemPoissonSolver:
    def __init__(self, n_grid: int = 6) -> None:
        self.n_grid = int(n_grid)

    def solve_peak_temp(self, conductivity: float) -> dict:
        k = float(max(conductivity, 0.05))
        xs = np.linspace(0.0, 1.0, self.n_grid)
        mesh = skfem.MeshTri.init_tensor(xs, xs)
        basis = skfem.Basis(mesh, skfem.ElementTriP1())

        @skfem.BilinearForm
        def a_form(u, v, _):
            return k * dot(grad(u), grad(v))

        @skfem.LinearForm
        def l_form(v, _):
            return 1.0 * v

        A = skfem.asm(a_form, basis)
        b = skfem.asm(l_form, basis)
        D = basis.get_dofs().all()
        u = skfem.solve(*skfem.condense(A, b, D=D))
        return {"max_u": round(float(np.max(u)), 6), "n_dofs": int(basis.N)}


def solve_heat_2d(conductivity: float = 2.0) -> dict:
    return SkfemPoissonSolver(n_grid=6).solve_peak_temp(conductivity)


def self_test(context: dict | None = None) -> dict:
    r_lo = solve_heat_2d(1.0)
    r_hi = solve_heat_2d(2.0)
    # Physical monotonicity invariant: doubling conductivity halves peak temperature!
    ratio = r_lo["max_u"] / max(r_hi["max_u"], 1e-12)
    assert abs(ratio - 2.0) < 1e-3, f"Conservation/scaling check failed: ratio={ratio}"
    return {"passed": True, "scaling_ratio": round(ratio, 5)}
'''
    ok_sk, cert_sk = ws.install_tool(
        "skfem_heat_2d",
        skfem_tool_src,
        domain_id="pde_topology",
        kind="forward_solver",
        entrypoint="solve_heat_2d",
        certify=True,
    )
    assert ok_sk, f"skfem class tool failed OS-isolated certification: {cert_sk.errors}"

    # 3C. Install domain-specific optical policy AND domain-agnostic meta-policy (`domain_id="*"`)
    ok_mp, cert_mp = ws.install_policy(
        "active_budget_allocator",
        build_active_budget_allocator_source(),
        domain_id="*",
        kind="budget_allocator",
        entrypoint="allocate_budget",
        certify=True,
    )
    assert ok_mp, f"meta-policy certification failed: {cert_mp.errors}"

    optics_pol_src = '''
def check_feasible(candidate: dict) -> dict:
    return {"feasible": float(candidate.get("thickness_nm", 50.0)) >= 20.0, "failed": []}

def self_test(context: dict | None = None) -> dict:
    assert check_feasible({"thickness_nm": 25.0})["feasible"] is True
    assert check_feasible({"thickness_nm": 10.0})["feasible"] is False
    return {"passed": True}
'''
    ok_op, _ = ws.install_policy(
        "optics_min_feature",
        optics_pol_src,
        domain_id="metamaterials",
        kind="feasible_projection",
        entrypoint="check_feasible",
        certify=True,
    )
    assert ok_op

    # Execute real torch & skfem modules in OS-isolated subprocesses
    torch_res = ws.execute_asset("exec_tools", "adjoint_optics_torch", "optimize_phase", 0.0, 0.8)
    assert torch_res["error"] < 0.05
    skfem_res = ws.execute_asset("exec_tools", "skfem_heat_2d", "solve_heat_2d", 2.0)
    assert skfem_res["max_u"] > 0.0 and skfem_res["n_dofs"] == 36

    # Enforce strict Thin-Mem <= 1200 char cap
    ws.add_thin_mem_entry(
        "opt_idx",
        "Use adjoint_optics_torch for smooth phase optimization in metamaterials.",
        domain_id="metamaterials",
        linked_asset_ids=("adjoint_optics_torch",),
    )
    ws.add_thin_mem_entry(
        "meta_idx",
        "Use active_budget_allocator (*) to split 10-call budgets cleanly.",
        domain_id="*",
        linked_asset_ids=("active_budget_allocator",),
    )
    assert len(ws.thin_mem_path.read_text(encoding="utf-8")) <= MAX_THIN_MEM_CHARS
    with pytest.raises(ValueError, match="char cap exceeded"):
        ws.add_thin_mem_entry("bloat", "X" * 1300, domain_id="*")

    # Persistence reload check
    reloaded = WorkspaceActorHarness.load(ws_root)
    assert reloaded.digest == ws.digest
    assert set(reloaded.tools.keys()) == {"adjoint_optics_torch", "skfem_heat_2d"}

    # 3D. CRITICAL CROSS-DOMAIN SHIFT RECERTIFICATION: `metamaterials` -> `pde_topology`
    v_pde = VerifierSnapshot(
        "V1",
        1,
        "V0",
        t2_predicates=(
            TastePredicate("pde_min_k", "conductivity", ">=", 0.5, "Minimum conductivity >= 0.5", domain_id="pde_topology"),
        ),
    )
    recert = recertify_workspace_harness(
        reloaded,
        old_verifier=VerifierSnapshot("V0", 0, None),
        new_verifier=v_pde,
        target_domain_id="pde_topology",
    )
    # Optical assets MUST be quarantined STALE (0% negative transfer!)
    assert reloaded.tools["adjoint_optics_torch"].status == "STALE"
    assert reloaded.policies["optics_min_feature"].status == "STALE"
    assert any(e.entry_id == "opt_idx" and e.status == "STALE" for e in reloaded.thin_mem)
    # Domain-agnostic meta-policy (`*`) & target-domain `skfem` tool MUST survive ACTIVE!
    assert reloaded.policies["active_budget_allocator"].status == "ACTIVE"
    assert reloaded.tools["skfem_heat_2d"].status == "ACTIVE"
    assert recert.transferred_cross_domain_count >= 1
    assert recert.marked_stale_count >= 3

    # Quarantined optical tool refuses execution & is excluded from Harbor staging!
    with pytest.raises(RuntimeError, match="non-ACTIVE"):
        reloaded.execute_asset("exec_tools", "adjoint_optics_torch", "optimize_phase", 0.0, 0.8)

    staged = reloaded.stage_into_task_workspace(tmp_path / "harbor_stage", domain_id="pde_topology")
    assert (staged / "tools" / "skfem_heat_2d.py").is_file()
    assert not (staged / "tools" / "adjoint_optics_torch.py").exists()
    assert (staged / "policies" / "active_budget_allocator.py").is_file()
    assert not (staged / "policies" / "optics_min_feature.py").exists()

    # White-box workspace diff
    wdiff = diff_workspace_harnesses(before_snap, reloaded)
    assert "adjoint_optics_torch" in wdiff.added_tools
    assert "adjoint_optics_torch" in wdiff.staled_tools
    assert "active_budget_allocator" in wdiff.added_policies
    assert "optics_min_feature" in wdiff.staled_policies
    assert any("meta_idx" in line for line in wdiff.thin_mem_added_lines)

    # 3E. Verifier-shift auto-recompilation of feasible_projection on disk (`V1 -> V2`)
    ok_fp, _ = reloaded.install_policy(
        "feasible_proj_pde",
        (
            "def check_feasible(candidate, report=None):\n"
            "    return {'feasible': float(candidate.get('conductivity', 1.0)) >= 0.5, 'failed': []}\n"
            "def self_test(ctx=None):\n"
            "    return {'passed': True}\n"
        ),
        domain_id="pde_topology",
        kind="feasible_projection",
        entrypoint="check_feasible",
        compiled_predicate_ids=("pde_min_k",),
        verifier_digest=v_pde.digest,
        certify=True,
    )
    assert ok_fp
    v_pde_v2 = VerifierSnapshot(
        "V2",
        2,
        "V1",
        t2_predicates=(
            TastePredicate("pde_min_k", "conductivity", ">=", 1.2, "Tightened conductivity >= 1.2", domain_id="pde_topology"),
        ),
    )
    recert_v2 = recertify_workspace_harness(
        reloaded,
        old_verifier=v_pde,
        new_verifier=v_pde_v2,
        target_domain_id="pde_topology",
        auto_recompile_t2_policy=True,
    )
    assert recert_v2.auto_recompiled_count == 1
    assert reloaded.execute_asset("exec_policy", "feasible_proj_pde", "check_feasible", {"conductivity": 0.8})["feasible"] is False
    assert reloaded.execute_asset("exec_policy", "feasible_proj_pde", "check_feasible", {"conductivity": 1.5})["feasible"] is True


# ---------------------------------------------------------------------------
# 4. End-to-End HarborDualEvolutionRunner + 5 Harbor Wrappers Across 2 Domains
# ---------------------------------------------------------------------------


def _make_two_domain_harbor_tasks(root: Path) -> tuple[Path, Path]:
    # Domain 1: Photonics multilayer quarter-wave reflection task (numpy + LF baseline)
    phot_schema = {
        "type": "object",
        "required": ["thickness_nm", "index_contrast"],
        "properties": {
            "thickness_nm": {"type": "number", "minimum": 10.0, "maximum": 140.0},
            "index_contrast": {"type": "number", "minimum": 0.2, "maximum": 1.6},
        },
    }
    phot_lf = '''
import math

def evaluate(candidate: dict) -> dict:
    d = float(candidate["thickness_nm"])
    dn = float(candidate["index_contrast"])
    # Fast single-bounce reflectance approximation
    r_est = 1.0 - math.exp(-1.4 * dn) * (0.2 + ((d - 75.0) / 55.0) ** 2)
    r_est = max(0.0, min(1.0, r_est))
    margin = r_est - 0.68
    return {
        "passed": margin >= 0.0,
        "primary_score": round(r_est, 6),
        "min_margin": round(margin, 6),
        "margins": {"reflectance": round(margin, 6)},
        "metrics": {"reflectance": round(r_est, 6)},
        "descriptors": {"thickness_nm": round(d, 3), "index_contrast": round(dn, 4)},
    }
'''
    phot_hf = '''
import math
import numpy as np

def verify(candidate: dict) -> dict:
    d = float(candidate["thickness_nm"])
    dn = float(candidate["index_contrast"])
    # Multi-wavelength dispersion-averaged transfer-matrix style exact check
    wls = np.linspace(500.0, 620.0, 7)
    n1 = 1.45 + dn
    phase = 2.0 * np.pi * n1 * d / wls
    r_spec = np.clip((dn / (dn + 0.45)) * (0.65 + 0.35 * np.sin(phase) ** 2), 0.0, 1.0)
    r_mean = float(np.mean(r_spec))
    m_refl = r_mean - 0.55
    m_thick = (d - 20.0) / 100.0
    min_m = min(m_refl, m_thick)
    return {
        "passed": min_m >= 0.0,
        "primary_score": round(r_mean, 6),
        "min_margin": round(min_m, 6),
        "margins": {"reflectance": round(m_refl, 6), "min_thickness": round(m_thick, 6)},
        "metrics": {"reflectance": round(r_mean, 6)},
        "descriptors": {"thickness_nm": round(d, 3), "index_contrast": round(dn, 4)},
        "reasons": [] if min_m >= 0.0 else ["reflectance_or_thickness_failed"],
    }
'''
    phot_dir = _write_harbor_task_dir(
        root,
        task_id="harbor_photonics_bragg",
        domain_id="photonics_rcwa",
        title="Broadband Photonic Coating",
        schema=phot_schema,
        verify_body=phot_hf,
        low_fid_source=phot_lf,
    )

    # Domain 2: Real 2D `skfem` Finite-Element PDE heat conduction task
    pde_schema = {
        "type": "object",
        "required": ["conductivity", "source_scale"],
        "properties": {
            "conductivity": {"type": "number", "minimum": 0.4, "maximum": 4.0},
            "source_scale": {"type": "number", "minimum": 0.5, "maximum": 2.0},
        },
    }
    pde_lf = '''
def evaluate(candidate: dict) -> dict:
    k = float(candidate["conductivity"])
    q = float(candidate["source_scale"])
    # Analytical 1D-lumped peak temperature estimate for unit square
    t_peak_est = 0.073 * q / max(k, 1e-6)
    m_temp = 0.065 - t_peak_est
    m_mat = 3.2 - k
    min_m = min(m_temp, m_mat)
    score = max(0.0, 1.0 - 5.0 * t_peak_est - 0.05 * k)
    return {
        "passed": min_m >= 0.0,
        "primary_score": round(score, 6),
        "min_margin": round(min_m, 6),
        "margins": {"peak_temp": round(m_temp, 6), "material_cost": round(m_mat, 6)},
        "metrics": {"peak_temp": round(t_peak_est, 6)},
        "descriptors": {"conductivity": round(k, 4), "source_scale": round(q, 4)},
    }
'''
    pde_hf = '''
import numpy as np
import skfem
from skfem.helpers import dot, grad

def verify(candidate: dict) -> dict:
    k = float(candidate["conductivity"])
    q = float(candidate["source_scale"])
    xs = np.linspace(0.0, 1.0, 6)
    mesh = skfem.MeshTri.init_tensor(xs, xs)
    basis = skfem.Basis(mesh, skfem.ElementTriP1())

    @skfem.BilinearForm
    def a_form(u, v, _):
        return k * dot(grad(u), grad(v))

    @skfem.LinearForm
    def l_form(v, _):
        return q * v

    A = skfem.asm(a_form, basis)
    b = skfem.asm(l_form, basis)
    D = basis.get_dofs().all()
    u = skfem.solve(*skfem.condense(A, b, D=D))
    t_peak = float(np.max(u))
    m_temp = 0.065 - t_peak
    m_mat = 3.2 - k
    min_m = min(m_temp, m_mat)
    score = max(0.0, 1.0 - 5.0 * t_peak - 0.05 * k)
    return {
        "passed": min_m >= 0.0,
        "primary_score": round(score, 6),
        "min_margin": round(min_m, 6),
        "margins": {"peak_temp": round(m_temp, 6), "material_cost": round(m_mat, 6)},
        "metrics": {"peak_temp": round(t_peak, 6)},
        "descriptors": {"conductivity": round(k, 4), "source_scale": round(q, 4)},
        "reasons": [] if min_m >= 0.0 else ["pde_temp_or_cost_failed"],
    }
'''
    pde_dir = _write_harbor_task_dir(
        root,
        task_id="harbor_pde_heat_2d",
        domain_id="pde_topology_skfem",
        title="2D Finite-Element Thermal Spreader",
        schema=pde_schema,
        verify_body=pde_hf,
        low_fid_source=pde_lf,
    )
    return phot_dir, pde_dir


def test_harbor_dual_evolution_and_wrappers_cross_domain_two_real_tasks(tmp_path: Path) -> None:
    phot_dir, pde_dir = _make_two_domain_harbor_tasks(tmp_path / "tasks")
    phot_task = load_harbor_task(phot_dir)
    pde_task = load_harbor_task(pde_dir)
    assert phot_task.domain_id == "photonics_rcwa"
    assert pde_task.domain_id == "pde_topology_skfem"

    # 4A. Compare all 5 domain-agnostic Harbor wrappers across Domain 1 -> Domain 2 shift
    ours_ws = WorkspaceActorHarness.init(tmp_path / "ours_ws")
    # Seed a domain-specific photonics tool into Ours before running Domain 1
    ok_seed, _ = ours_ws.install_tool(
        "photonics_tmm_helper",
        "def helper(x):\n    return float(x) * 2.0\ndef self_test(ctx=None):\n    return {'passed': helper(2.0) == 4.0}\n",
        domain_id="photonics_rcwa",
        kind="forward_solver",
        entrypoint="helper",
        certify=True,
    )
    assert ok_seed

    wrappers = {
        "B0": B0_BareHarborAgent(),
        "B1": B1_TextMemoryWrapper(),
        "B2": B2_UncertifiedSkillWrapper(),
        "B3": B3_UnverifiedToolWrapper(tmp_path / "b3_ws"),
        "Ours": Ours_MetronWorkspaceWrapper(ours_ws),
    }

    r1_trajs = {}
    for key, w in wrappers.items():
        tr1 = w.solve_harbor_task(phot_task, max_oracle_calls=4, seed=7)
        assert tr1.oracle_calls_used <= 4
        w.evolve_from_trajectory(tr1)
        r1_trajs[key] = tr1

    # Switch to Domain 2 (`pde_topology_skfem`) and audit cross-domain contamination!
    r2_trajs = {}
    for key, w in wrappers.items():
        tr2 = w.solve_harbor_task(pde_task, max_oracle_calls=4, seed=11)
        assert tr2.oracle_calls_used <= 4
        r2_trajs[key] = tr2

    # Uncertified baselines leak prior-domain photonics reflections/skills/tools into 2D PDE task:
    assert len(r2_trajs["B1"].foreign_domain_assets_active) > 0
    assert len(r2_trajs["B2"].foreign_domain_assets_active) > 0
    assert len(r2_trajs["B3"].foreign_domain_assets_active) > 0

    # Ours quarantines ALL photonics assets -> ZERO foreign-domain contamination, while
    # transferring domain-agnostic meta-policy (`active_budget_allocator`) cleanly!
    assert r2_trajs["Ours"].foreign_domain_assets_active == ()
    assert "photonics_tmm_helper" in r2_trajs["Ours"].stale_assets_quarantined
    assert "active_budget_allocator" in r2_trajs["Ours"].active_asset_ids
    assert r2_trajs["Ours"].passed is True
    assert ours_ws.active_thin_mem_chars <= MAX_THIN_MEM_CHARS

    # 4B. End-to-End `HarborDualEvolutionRunner` across Round 1 (photonics) -> Round 2 (2D skfem PDE)
    runner_ws = tmp_path / "runner_ws"
    runner = HarborDualEvolutionRunner(runner_ws)

    fb_phot = [
        HumanFeedback(
            feedback_id="hf_phot_thick_py",
            round_index=1,
            domain_id="photonics_rcwa",
            kind="verdict",
            candidate_ids=("c_thin_bad",),
            human_approved=False,
            rationale="Require coating thickness >= 35 nm for deposition uniformity.",
            extracted_rules=(
                {
                    "tier": "t2",
                    "predicate_id": "phot_min_thick_35",
                    "field": "thickness_nm",
                    "op": ">=",
                    "value": 35.0,
                    "domain_id": "photonics_rcwa",
                    "description": "Minimum thickness >= 35 nm.",
                },
                {
                    "tier": "t2_python",
                    "checker_id": "phot_contrast_guard",
                    "domain_id": "photonics_rcwa",
                    "source_code": (
                        "def check_taste(candidate, report):\n"
                        "    dn = candidate.get('index_contrast')\n"
                        "    if dn is not None and float(dn) > 1.55:\n"
                        "        return {'passed': False, 'margin': 1.55 - float(dn), 'reason': 'unrealistic_index_contrast'}\n"
                        "    return {'passed': True, 'margin': 0.1, 'reason': 'ok'}\n"
                    ),
                },
            ),
        )
    ]
    extra_cands = {
        "c_thin_bad": CandidateRecord(
            candidate_id="c_thin_bad",
            task_id="harbor_photonics_bragg",
            domain_id="photonics_rcwa",
            descriptors={"thickness_nm": 22.0, "index_contrast": 1.2},
            primary_score=0.70,
            oracle_fidelity_tier="reference",
            perturbed_feasible=True,
            metadata={"raw_candidate": {"thickness_nm": 22.0, "index_contrast": 1.2}},
        )
    }
    rep1 = runner.run_round(
        round_index=1,
        harbor_tasks=[phot_dir],
        max_oracle_calls=4,
        new_human_feedback=fb_phot,
        extra_feedback_candidates=extra_cands,
        actor_tool_proposals=[
            {
                "tool_id": "photonics_phase_tool",
                "domain_id": "photonics_rcwa",
                "kind": "forward_solver",
                "entrypoint": "quarter_wave_nm",
                "source_code": (
                    "def quarter_wave_nm(wl_nm: float, n_eff: float) -> float:\n"
                    "    return float(wl_nm) / (4.0 * float(n_eff))\n"
                    "def self_test(ctx=None):\n"
                    "    assert abs(quarter_wave_nm(600.0, 2.0) - 75.0) < 1e-6\n"
                    "    return {'passed': True}\n"
                ),
            }
        ],
        seed=13,
    )
    assert rep1.verifier_result.adopted is True
    assert "phot_contrast_guard" in rep1.verifier_result.diff_report.added_t2_checkers
    assert "exec_tools:photonics_phase_tool" in rep1.installed_assets
    assert "exec_policy:feasible_proj_photonics_rcwa" in rep1.installed_assets
    assert rep1.blindspot_signal.round_index == 1
    assert (runner_ws / "blindspot_signal.json").is_file()

    # Round 2 switches domain to 2D `skfem` PDE: photonics tool & policy MUST be quarantined STALE!
    rep2 = runner.run_round(
        round_index=2,
        harbor_tasks=[pde_dir],
        max_oracle_calls=4,
        seed=19,
    )
    assert runner.harness.tools["photonics_phase_tool"].status == "STALE"
    assert runner.harness.policies["feasible_proj_photonics_rcwa"].status == "STALE"
    assert runner.harness.policies["active_budget_allocator"].status == "ACTIVE"
    assert rep2.trajectories[0].foreign_domain_assets_active == ()
    assert rep2.trajectories[0].passed is True
    assert rep2.blindspot_signal.solved_task_ids == ("harbor_pde_heat_2d",)

    # 4C. Smoke-test `metron evolve-harbor` CLI subcommand on real Harbor task directory
    cli_ws = tmp_path / "cli_harbor_ws"
    rc = cli_main(
        [
            "evolve-harbor",
            "--task-dir",
            str(pde_dir),
            "--workspace",
            str(cli_ws),
            "--max-oracle-calls",
            "3",
            "--seed",
            "42",
        ]
    )
    assert rc == 0
    assert (cli_ws / "verifier_active.json").is_file()
    assert (cli_ws / "actor_workspace" / "manifest.json").is_file()
    assert (cli_ws / "actor_workspace" / "thin_mem.md").is_file()
    assert (cli_ws / "blindspot_signal.json").is_file()
