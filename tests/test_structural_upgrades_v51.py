"""Suite 13: Metron v5.1 Seven Structural Upgrades End-to-End Verification (`tests/test_structural_upgrades_v51.py`).

Covers all 7 structural upgrades:
  1. Declarative `PosetSpec` + 3-domain byte-identical `LawCourt` (`metamaterials`, `acoustics`, `pde_topology`)
     + PDE variational bounds, hidden-assumption narrowing (`isothermal_viscosity`), `U(W)` short-circuit & `red_line`.
  2. Noise-invariant AST structural anti-unification (`print`/`assert`/docstring/variable-name invariant + constant lifting),
     runtime `.metron_tool_io.jsonl` & AST call-site replay extraction, and `TOOL_ABI` micro-contract.
  3. Continuous Hyper-Box DNF Boolean algebra (`are_predicates_disjoint` sub-grid overlap detection, interval union
     coalescing `simplify_or_predicate`, and localized `failure_region` counterexample carving in Sleep Step 3).
  4. Three-stage speculative verification cascade (`Stage 1 Red-Line -> Stage 2 Conformal LF Gate -> Stage 3 HF Oracle`)
     in both `RedLineGuardedOracle` (`run_generation`) and `BlackboxOracleState` (`blackbox_mcp.py`).
  5. Micro MAP-Elites QD `INCUBATING` niche grid, multi-niche parallel Outer surgery, sequential paired confirmation
     (`check_sequential_paired_ratchet`), and Sleep Step 1 Counterfactual LOO free-rider skill pruning.
  6. Bidirectional solver `claims/*.py -> Deferred Phase 6 Sandboxed LawCourt -> REGISTRY -> Auto Red-Line` loop
     + Halton QMC / L-BFGS-B / Nelder-Mead hybrid adversarial court attack.
  7. Semantic AST/DNF patch fingerprinting (`0`-Oracle block of variable-renamed dead-end edits) + `CasebookBanditRouter`
     UCB1 posterior shift away from repeatedly falsified Outer surgery operators.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil
from typing import Any, Mapping

from metron.actor.inner_harness import derive_subclass_branch, init_base_inner_harness, load_inner_harness_instance, run_asset_self_test
from metron.actor.memory_hooks import compute_local_task_coordinates, pre_oracle_hook, pre_solve_hook
from metron.actor.skill_contract import detect_compilable_scratch_cluster
from metron.actor.tool_synthesis import record_tool_io
from metron.core.harbor import HarborTaskSpec, extract_harbor_oracle_source
from metron.dualpack.casebook import Casebook
from metron.dualpack.harbor_bridge import (
    commit_commons_claims,
    commit_frontier_updates,
    generate_frontier_harbor_tasks,
    make_rescale_verifier,
    record_episode_to_substrate,
    refresh_solver_view,
    seed_red_lines_from_commons,
)
from metron.dualpack.laws import LawBook
from metron.dualpack.poset import PDE_TOPOLOGY_POSET, poset_antichain, poset_dominates
from metron.evolution.casebook_router import CasebookBanditRouter, compute_semantic_patch_signature
from metron.evolution.outer_harness import OuterHarnessOptimizer
from metron.generator.blackbox_mcp import BlackboxOracleState
from metron.kernel.archive import MetronArchive
from metron.kernel.qd_pool import check_sequential_paired_ratchet
from metron.loop.generation import GenerationConfig, RedLineGuardedOracle, run_generations
from metron.loop.sleep_consolidation import SleepTriggerConfig, run_sleep_consolidation
from metron.verifier.box_algebra import are_predicates_disjoint, merge_with_failure_carving, simplify_or_predicate
from metron.verifier.fidelity_router import HarborFidelityRouter
from metron.verifier.schema import VerifierSnapshot

ROOT = Path(__file__).resolve().parent.parent
EM_PUB = ROOT / "packs" / "metamaterials" / "public"
AC_PUB = ROOT / "packs" / "acoustics" / "public"
PDE_PUB = ROOT / "packs" / "pde_topology" / "public"


def _make_mock_task(root: Path, task_id: str, domain_id: str = "metamaterials", spec: Mapping[str, Any] | None = None) -> HarborTaskSpec:
    tdir = root / task_id
    env, tst = tdir / "environment", tdir / "tests"
    env.mkdir(parents=True, exist_ok=True)
    tst.mkdir(parents=True, exist_ok=True)
    is_pde = domain_id == "pde_topology"
    schema = (
        {"type": "object", "required": ["k_r_ratio", "k_theta_ratio"], "properties": {"k_r_ratio": {"type": "number"}, "k_theta_ratio": {"type": "number"}}}
        if is_pde else
        {"type": "object", "required": ["layers"], "properties": {"layers": {"type": "array", "items": {"type": "object"}}}}
    )
    (env / "candidate_schema.json").write_text(json.dumps(schema), encoding="utf-8")
    if is_pde:
        tol = float((spec or {}).get("cloak_tol", 0.16))
        (tst / "verify_candidate.py").write_text(
            "import argparse, json, math\nfrom pathlib import Path\n"
            "def verify(c):\n"
            "    kr, kt = float(c.get('k_r_ratio', 0)), float(c.get('k_theta_ratio', 0))\n"
            "    err = abs(math.sqrt(max(kr * kt, 1e-9)) - 1.0) + abs(kt - 4.0 * kr) * 0.05\n"
            f"    mg = {tol} - err; ok = bool(kr > 0 and kt > 1.0 and mg >= 0)\n"
            "    return {'passed': ok, 'reward': 1.0 if ok else 0.0, 'primary_score': round(1.0 - err, 6), 'min_margin': round(mg, 6), 'metrics': {'cloak_distortion': round(err, 6)}}\n"
            "if __name__ == '__main__':\n"
            "    ap = argparse.ArgumentParser(); ap.add_argument('--app-dir'); ap.add_argument('--log-dir'); a = ap.parse_args()\n"
            "    rep = verify(json.loads((Path(a.app_dir) / 'candidate.json').read_text()))\n"
            "    (Path(a.log_dir) / 'reward.json').write_text(json.dumps(rep))\n",
            encoding="utf-8",
        )
    else:
        (tst / "verify_candidate.py").write_text(
            "import argparse, json\nfrom pathlib import Path\n"
            "ap = argparse.ArgumentParser(); ap.add_argument('--app-dir'); ap.add_argument('--log-dir'); a = ap.parse_args()\n"
            "c = json.loads((Path(a.app_dir) / 'candidate.json').read_text())\n"
            "d_sum = sum(float(x.get('d', 0.0)) for x in (c.get('layers') or ()) if isinstance(x, dict))\n"
            "mg = round(d_sum - 2.0, 4); ok = bool(c.get('layers') and mg >= 0.0)\n"
            "rep = {'passed': ok, 'reward': 1.0 if ok else 0.0, 'primary_score': round(0.5 + 0.1 * mg, 4), 'min_margin': mg}\n"
            "(Path(a.log_dir) / 'reward.json').write_text(json.dumps(rep))\n",
            encoding="utf-8",
        )
    meta: dict[str, Any] = {"tags": [domain_id, "whitebox_multifidelity"], "domain_id": domain_id}
    if spec is not None:
        meta["spec"] = dict(spec)
    return HarborTaskSpec(
        task_dir=tdir, task_id=task_id, domain_id=domain_id, track="whitebox_multifidelity",
        difficulty_tier="T3_FRONTIER", instruction_md=f"# {task_id}\nDesign `{domain_id}` candidate.\n",
        candidate_schema=schema, environment_dir=env, verify_script=tst / "verify_candidate.py",
        test_sh=None, low_fidelity_script=None, public_materials_path=None, metadata=meta,
    )


def test_upgrade1_poset_protocol_and_three_domain_byte_identical_lawcourt(tmp_path: Path) -> None:
    """Verify byte-identical LawCourt across EM/Acoustics/PDE, PDE hidden-assumption narrowing, and PDE Poset short-circuit + red_line."""
    for name in ("lawcourt.py", "quad.py"):
        em_b = (EM_PUB / "scripts" / name).read_bytes()
        assert em_b == (AC_PUB / "scripts" / name).read_bytes()
        assert em_b == (PDE_PUB / "scripts" / name).read_bytes()

    # Stage PDE commons copy and verify hidden-assumption narrowing (`isothermal_viscosity` on thermal-thinning coolant)
    packs_stage = tmp_path / "packs"
    pde_cdir = packs_stage / "pde_topology" / "public"
    pde_sdir = packs_stage / "pde_topology" / "solver"
    shutil.copytree(PDE_PUB, pde_cdir)

    spec_lc = importlib.util.spec_from_file_location("_lc_pde_t", pde_cdir / "scripts" / "lawcourt.py")
    lc_mod = importlib.util.module_from_spec(spec_lc)
    spec_lc.loader.exec_module(lc_mod)  # type: ignore[union-attr]

    naive_claim = packs_stage / "pde_topology" / "naive_darcy.py"
    naive_claim.write_text(
        "from __future__ import annotations\nimport importlib.util\nfrom pathlib import Path\n"
        "def _adapter():\n"
        "    for p in Path(__file__).resolve().parents:\n"
        "        if (f := p / 'public' / 'scripts' / 'court_adapter.py').is_file():\n"
        "            s = importlib.util.spec_from_file_location('_ca', f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m\n"
        "    raise FileNotFoundError('court_adapter.py')\n"
        "A = _adapter()\n"
        "CLAIM = {'kind': 'bound', 'name': 'naive_nonisothermal_darcy', 'observable': 'hele_shaw_darcy_conductance',\n"
        "         'statement': 'omits isothermal_viscosity', 'assumptions': ['linear', 'passive', 'variational_elliptic'],\n"
        "         'setting_space': {'temp_k': [300.0, 365.0]}}\n"
        "def applies(s, d): return True\n"
        "def rhs(s, d): st = A.build(d); g = float(st['gamma']); return (1.0 - g) + 1e-5 * g\n",
        encoding="utf-8",
    )
    court = lc_mod.Court(pde_cdir, n_samples=90, seed=7, n_starts=2, max_iter=35, narrow_tries=2)
    verdict = court.hear(naive_claim, {"side": "test", "author": "t"}, write=False)
    assert verdict["verdict"] == "falsified"
    assert (verdict.get("narrowed") or {}).get("term") == "isothermal_viscosity"

    # Verify PDE LawBook red_line seeding, local coordinates, witness recording, and U(W) Poset short-circuit!
    lb = LawBook(pde_sdir, pde_cdir)
    seeded = seed_red_lines_from_commons(pde_cdir, lb)
    assert len(seeded) >= 2

    t_strict = _make_mock_task(tmp_path / "pde_tasks", "t_pde_strict", "pde_topology", spec={"pde_family": "thermal_cloak", "cloak_tol": 0.08, "d_allowed": 1.0})
    coords0 = compute_local_task_coordinates(t_strict, lawbook=lb, commons_dir=pde_cdir)
    assert coords0["k"] == 0 and float(coords0["eta"]) > 0.0 and coords0["eta_cov"] == 0.0

    rec_w = record_episode_to_substrate(
        "pde_topology", t_strict, {"k_r_ratio": 0.5, "k_theta_ratio": 2.0},
        {"passed": True, "primary_score": 1.0, "min_margin": 0.08, "metrics": {"cloak_distortion": 0.0}},
        solver_dir=pde_sdir, packs_root=packs_stage,
    )
    assert rec_w["witness_added"] is True
    lb2 = LawBook(pde_sdir, pde_cdir)
    w_cards = lb2.active("witness")
    assert poset_dominates(w_cards[0], {"pde_family": "thermal_cloak", "cloak_tol": 0.14}, PDE_TOPOLOGY_POSET)
    assert len(poset_antichain([w_cards[0], {**w_cards[0], "worst_distortion": 0.09}], PDE_TOPOLOGY_POSET)) == 1

    t_looser = _make_mock_task(tmp_path / "pde_tasks", "t_pde_looser", "pde_topology", spec={"pde_family": "thermal_cloak", "cloak_tol": 0.14, "d_allowed": 1.0})
    hook_res = pre_solve_hook(t_looser, lb2, tmp_path / "w_pde_short", allow_short_circuit=True, rescale_verify_fn=make_rescale_verifier("pde_topology", packs_root=packs_stage))
    assert hook_res.short_circuited is True and hook_res.via == "span_exact"

    # Impossible PDE spec (`d_allowed = 0.05` -> `eta > 1.0`) blocked by deductive Wiener red_line at 0 Oracle cost!
    t_imp_pde = _make_mock_task(tmp_path / "pde_tasks", "t_pde_imp", "pde_topology", spec={"pde_family": "thermal_cloak", "cloak_tol": 0.01, "anisotropy_req": 900.0, "d_allowed": 0.1})
    gate_pde = pre_oracle_hook({"k_r_ratio": 0.2, "k_theta_ratio": 5.0}, {"task_spec": t_imp_pde, "domain_id": "pde_topology", "commons_dir": pde_cdir}, lb2)
    assert gate_pde["allowed"] is False and "red_line_blocked" in gate_pde["reason"]
    vp = refresh_solver_view("pde_topology", solver_dir=pde_sdir, packs_root=packs_stage)
    assert json.loads(vp.read_text("utf-8"))["coverage_boundary"]["thermal_cloak"] > 0.0


def test_upgrade2_ast_anti_unification_noise_invariance_callsite_io_and_tool_abi(tmp_path: Path) -> None:
    """Verify print/assert/docstring-invariant AST clustering, varying-constant lifting, and recorded/AST callsite TOOL_ABI compilation."""
    s1 = tmp_path / "ep1" / "scratch" / "s1.py"
    s2 = tmp_path / "ep2" / "scratch" / "s2.py"
    s3 = tmp_path / "ep3" / "scratch" / "s3.py"
    for p in (s1, s2, s3):
        p.parent.mkdir(parents=True, exist_ok=True)
    s1.write_text(
        "def minimax_step(residuals, weights):\n"
        "    \"\"\"Episode 1 helper with docstring.\"\"\"\n"
        "    print('debug ep1', len(residuals))\n"
        "    span = max(residuals) - min(residuals)\n"
        "    scaled = span * 0.25 + min(weights)\n"
        "    return {'val': scaled}\n",
        encoding="utf-8",
    )
    s2.write_text(
        "def score_corners(err_vec, w_vec):\n"
        "    assert len(err_vec) > 0\n"
        "    delta = max(err_vec) - min(err_vec)\n"
        "    out = delta * 0.50 + min(w_vec)\n"
        "    print('out=', out)\n"
        "    return {'val': out}\n",
        encoding="utf-8",
    )
    s3.write_text(
        "def eval_gap(r_list, m_list):\n"
        "    w = max(r_list) - min(r_list)\n"
        "    ans = w * 0.75 + min(m_list)\n"
        "    return {'val': ans}\n",
        encoding="utf-8",
    )
    clusters = detect_compilable_scratch_cluster([s1, s2, s3], min_occurrences=3)
    assert len(clusters) == 1 and clusters[0]["occurrence_count"] == 3
    assert len(clusters[0]["lifted_hyperparams"]) == 1
    assert "_au_c0" in clusters[0]["anti_unified_source"]

    # Pyrrhic distillation with custom non-aliased composite arguments resolved via recorded `.metron_tool_io.jsonl` & AST call-sites
    archive = MetronArchive(tmp_path / "arch_u2")
    v0 = VerifierSnapshot("V0", 0, None)
    init_base_inner_harness(archive, aligned_verifier_digest=v0.digest)
    ws = tmp_path / "ws_u2"
    (ws / "scratch").mkdir(parents=True, exist_ok=True)

    @record_tool_io(ws / ".metron_tool_io.jsonl")
    def custom_bundle_solver(bundle: dict) -> dict:
        return {"ratio": float(bundle["nested"]["alpha"]) / float(bundle["nested"]["beta"])}

    assert custom_bundle_solver({"nested": {"alpha": 3.0, "beta": 1.5}})["ratio"] == 2.0
    (ws / "scratch" / "bundle_op.py").write_text(
        "def custom_bundle_solver(bundle: dict) -> dict:\n"
        "    a = float(bundle['nested']['alpha'])\n"
        "    b = float(bundle['nested']['beta'])\n"
        "    return {'ratio': a / b}\n",
        encoding="utf-8",
    )
    archive.save_trace("g2_base", "t_u2", trajectory_jsonl="ran bundle_op\n", certificate={"passed": True, "domain_id": "metamaterials"}, workspace_dir=ws, calls_used=8, max_calls=10)
    rep = run_sleep_consolidation(2, archive, active_branch_id="base_v0", force=True)
    assert "tools/custom_bundle_solver.py" in rep["distilled_tools"]
    cons_dir = archive.inner_harnesses_dir / rep["consolidated_branch_id"]
    tool_py = cons_dir / "tools" / "custom_bundle_solver.py"
    assert "TOOL_ABI =" in tool_py.read_text("utf-8")
    assert run_asset_self_test(tool_py, timeout_sec=4.5).passed is True


def test_upgrade3_hyperbox_dnf_algebra_subgrid_overlap_and_failure_carving(tmp_path: Path) -> None:
    """Verify continuous interval disjointness (sub-grid overlap), interval union coalescing, and localized failure carving."""
    assert are_predicates_disjoint("eta > 0.721 and eta < 0.724", "eta >= 0.723 and eta <= 0.726") is False
    assert are_predicates_disjoint("eta <= 0.4", "eta > 0.4") is True
    assert are_predicates_disjoint("eta > eta_cov", "eta <= eta_cov") is True

    simp = simplify_or_predicate("f_lo >= 1.0 and f_lo <= 2.2", "f_lo >= 2.0 and f_lo <= 3.5")
    assert simp == "f_lo >= 1.0 and f_lo <= 3.5"

    # Failure carving: localized failure at incidence_angle_deg == 45.0 where neither constituent skill was simultaneously falsified
    carved_expr, info = merge_with_failure_carving(
        "f_lo >= 1.5 and f_lo <= 2.3 and polarization == 'TE'",
        "f_lo >= 2.1 and f_lo <= 3.0 and polarization == 'TE'",
        [{"id": "law-fail-45", "spec": {"f_lo": 2.2, "polarization": "TE", "incidence_angle_deg": 45.0, "d_allowed": 2.5}, "falsified_skills": []}],
        skill_ids=("sk_a", "sk_b"),
        enable_carving=True,
    )
    assert carved_expr is not None and info["carved"] is True
    assert "incidence_angle_deg != 45.0" in carved_expr


def test_upgrade4_three_stage_speculative_oracle_cascade_and_mcp_lf_gate(tmp_path: Path) -> None:
    """Verify Stage 1 Red-Line + Stage 2 Conformal LF `SAFE_REJECT_LF` + Stage 3 HF Oracle online calibration."""
    task = _make_mock_task(tmp_path / "cascade_t", "t_casc")

    def _fast_lf(cand: Mapping[str, Any]) -> dict[str, Any]:
        d_sum = sum(float(x.get("d", 0.0)) for x in (cand.get("layers") or ()) if isinstance(x, dict))
        mg = round(d_sum - 2.02, 4)  # close to HF `d_sum - 2.0` (max residual ~0.02)
        return {"passed": mg >= 0.0, "min_margin": mg, "primary_score": round(0.5 + 0.1 * mg, 4)}

    router = HarborFidelityRouter(low_fid_fn=_fast_lf, allow_safe_admit=False, min_calibration_samples=3)
    guarded = RedLineGuardedOracle(task, None, max_calls=6, fidelity_router=router)

    # First 3 candidates calibrate router via HF escalation (`calls_used == 3`)
    for d in (1.5, 2.2, 2.5):
        guarded.evaluate({"layers": [{"material": "foam", "d": d}]})
    assert guarded.oracle.calls_used == 3 and router.is_calibrated

    # Deeply infeasible candidate (`d = 0.2 -> lf_margin = -1.82`) is rejected by Stage 2 at 0 HF Oracle cost!
    rej = guarded.evaluate({"layers": [{"material": "foam", "d": 0.2}]})
    assert rej["passed"] is False and rej["blocked_by_low_fidelity"] is True
    assert guarded.lf_calls_saved == 1 and guarded.oracle.calls_used == 3
    assert len(guarded.observed_residuals) == 3

    # Same Stage-2 Conformal LF rejection inside `BlackboxOracleState` (`blackbox_mcp.py`)
    mcp = BlackboxOracleState(
        task={"task_id": task.task_id, "subdomain": "metamaterials", "problem_statement": "x", "candidate_schema": task.candidate_schema, "verifier_source": "def verify(c): return {'passed': False, 'min_margin': -1.0, 'primary_score': 0.0}\n"},
        ledger_path=tmp_path / "mcp_lf.jsonl", max_calls=5, fidelity_router=router,
    )
    mcp_out = mcp.oracle_evaluate({"layers": [{"material": "foam", "d": 0.1}]})
    assert mcp_out["blocked_by_low_fidelity"] is True and mcp.calls_used == 0 and mcp.lf_calls_saved == 1


def test_upgrade5_map_elites_qd_incubation_multi_niche_and_loo_free_rider_audit(tmp_path: Path) -> None:
    """Verify MAP-Elites QD niche deduplication, multi-niche parallel Outer proposals, sequential paired ratchet, and LOO free-rider pruning."""
    archive = MetronArchive(tmp_path / "arch_u5")
    v0 = VerifierSnapshot("V0", 0, None)
    init_base_inner_harness(archive, aligned_verifier_digest=v0.digest)

    for bid, mg, gain, niche in (
        ("inc_n1_weak", -0.30, 0.30, "metamaterials:th0_TE:physics_residual_gap"),
        ("inc_n1_elite", -0.15, 0.45, "metamaterials:th0_TE:physics_residual_gap"),  # same niche -> evicts inc_n1_weak!
        ("inc_n2_ortho", -0.25, 0.35, "metamaterials:th45_TM:skill_not_triggered"),
    ):
        derive_subclass_branch(archive, "base_v0", bid, domain_cluster="metamaterials", aligned_verifier_digest=v0.digest)
        archive.admit_incubating_branch(bid, generation=1, min_margin=mg, margin_gain=gain, max_incubating=3, aligned_verifier_digest=v0.digest, niche_key=niche)
    active_inc = {m["branch_id"] for m in archive.list_incubating_branches(aligned_verifier_digest=v0.digest)}
    assert active_inc == {"inc_n1_elite", "inc_n2_ortho"}

    # Sequential paired confirmation ratchet blocks noisy 1-win / 2-flat batch when min_confirm_tasks=2, admits 2-win / 0-loss
    dec_fail = check_sequential_paired_ratchet(
        [({"passed": False, "composite_score": 0.2, "oob_count": 0}, {"passed": True, "composite_score": 0.8, "oob_count": 0}),
         ({"passed": False, "composite_score": 0.2, "oob_count": 0}, {"passed": False, "composite_score": 0.2, "oob_count": 0})],
        min_confirm_tasks=2,
    )
    assert dec_fail.adopted is False
    dec_ok = check_sequential_paired_ratchet(
        [({"passed": False, "composite_score": 0.2, "oob_count": 0}, {"passed": True, "composite_score": 0.8, "oob_count": 0}),
         ({"passed": False, "composite_score": 0.3, "oob_count": 0}, {"passed": True, "composite_score": 0.9, "oob_count": 0})],
        min_confirm_tasks=2,
    )
    assert dec_ok.adopted is True

    # LOO Free-Rider Audit in Sleep Step 1: `sk_freerider` triggers on t_fr1 & t_fr2 where no-skill baseline already passed with higher margin!
    arch_fr = MetronArchive(tmp_path / "arch_fr")
    init_base_inner_harness(arch_fr, aligned_verifier_digest=v0.digest)
    b_fr = derive_subclass_branch(arch_fr, "base_v0", "trunk_fr", domain_cluster="metamaterials", aligned_verifier_digest=v0.digest)
    sk_p = b_fr / "skills" / "sk_freerider" / "SKILL.md"
    sk_p.parent.mkdir(parents=True, exist_ok=True)
    sk_p.write_text("---\nskill_id: sk_freerider\ntitle: Free Rider\nwhen: f_lo >= 1.0\nfalsify_if: m < -5\nprovenance: [tr-1]\n---\n## Hypothesis\nNo-op.\n", encoding="utf-8")
    arch_fr.promote_trunk_branch("trunk_fr", generation=1, score=0.8)
    for g, tid in ((1, "t_fr1"), (2, "t_fr2")):
        ws_no = tmp_path / f"ws_no_{g}"; ws_no.mkdir(parents=True, exist_ok=True)
        arch_fr.save_trace(f"g{g}_base", tid, trajectory_jsonl="baseline pass\n", certificate={"passed": True, "domain_id": "metamaterials", "oracle_report": {"passed": True, "min_margin": 0.45}}, workspace_dir=ws_no, calls_used=1, max_calls=6)
        ws_sk = tmp_path / f"ws_sk_{g}"; (ws_sk / "skills" / "sk_freerider").mkdir(parents=True, exist_ok=True)
        shutil.copy2(sk_p, ws_sk / "skills" / "sk_freerider" / "SKILL.md")
        arch_fr.save_trace(f"g{g}_base_sk", tid, trajectory_jsonl="ran sk_freerider\n", certificate={"passed": True, "domain_id": "metamaterials", "oracle_report": {"passed": True, "min_margin": 0.30}}, workspace_dir=ws_sk, calls_used=3, max_calls=6)
    rep_fr = run_sleep_consolidation(2, arch_fr, active_branch_id="trunk_fr", cfg=SleepTriggerConfig(min_gap=2, zombie_window_gens=2), force=True)
    assert "sk_freerider" in rep_fr["free_rider_skills"] and "sk_freerider" in rep_fr["pruned_skills"]


def test_upgrade6_bidirectional_solver_claim_ingestion_and_hybrid_adversarial_court(tmp_path: Path) -> None:
    """Verify solver `claims/*.py` deferred Phase 6 sandboxed hearing -> `REGISTRY.json` admission -> automatic Gen-2 `red_line`."""
    packs_stage = tmp_path / "packs_u6"
    cdir = packs_stage / "metamaterials" / "public"
    sdir = packs_stage / "metamaterials" / "solver"
    shutil.copytree(EM_PUB, cdir)
    # Keep only L-0001 (normal incidence) so oblique TE starts at k == 1 until solver discovers & submits oblique TE law!
    for f in (cdir / "laws").glob("L-*.py"):
        if not f.name.startswith("L-0001"):
            f.unlink()
    reg_p = cdir / "laws" / "REGISTRY.json"
    reg_d = json.loads(reg_p.read_text("utf-8"))
    reg_d["laws"] = {"L-0001": reg_d["laws"]["L-0001"]}
    reg_d["terms"] = {}
    reg_p.write_text(json.dumps(reg_d, indent=2) + "\n", encoding="utf-8")

    archive = MetronArchive(tmp_path / "arch_u6")
    lawbook = LawBook(sdir, cdir)
    seed_red_lines_from_commons(cdir, lawbook)
    t_oblique = _make_mock_task(
        tmp_path / "tasks_u6", "t_oblique_te",
        spec={"f_lo": 2.0, "f_hi": 5.0, "r_db_max": -12.0, "d_allowed": 4.0, "incidence_angle_deg": 45.0, "polarization": "TE"},
    )
    assert compute_local_task_coordinates(t_oblique, lawbook=lawbook, commons_dir=cdir)["k"] == 1

    def _claiming_runner(*, task_spec: HarborTaskSpec, work_dir: Path, guarded_oracle: RedLineGuardedOracle, **_: Any) -> dict[str, Any]:
        c_dir = work_dir / "claims"
        c_dir.mkdir(parents=True, exist_ok=True)
        (c_dir / "oblique_te_claim.py").write_text(
            "from __future__ import annotations\nimport importlib.util, math\nfrom pathlib import Path\n"
            "def _adapter():\n"
            "    for p in Path(__file__).resolve().parents:\n"
            "        if (f := p / 'public' / 'scripts' / 'court_adapter.py').is_file():\n"
            "            s = importlib.util.spec_from_file_location('_ca', f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m\n"
            "    raise FileNotFoundError('court_adapter.py')\n"
            "A = _adapter()\n"
            "CLAIM = {'kind': 'sum_rule', 'name': 'solver_oblique_te', 'observable': 'ln_r_rel', 'statement': 'TE oblique cos',\n"
            "         'assumptions': ['linear', 'time_invariant', 'passive', 'causal', 'planar_layered', 'pec_backed'],\n"
            "         'setting_space': {'theta_deg': [0.0, 80.0], 'pol': 'TE', 'exit': 'pec'}, 'parents': ['L-0001']}\n"
            "def applies(s, d): return s.get('pol') == 'TE'\n"
            "def weight(s, l): st = A.static([l])[0]; return 0.0 if st['kind'] == 'sheet' else 2 * math.pi**2 * math.cos(math.radians(s['theta_deg'])) * st['mu_s']\n"
            "def rhs(s, d): return sum(weight(s, e) * float(e['d']) for e in d if 'sheet_g' not in e)\n",
            encoding="utf-8",
        )
        cand = {"layers": [{"material": "foam", "d": 2.6}]}
        rep = guarded_oracle.evaluate(cand)
        return {"task_id": task_spec.task_id, "passed": bool(rep["passed"]), "calls_used": guarded_oracle.oracle.calls_used, "best_primary_score": rep["primary_score"], "best_min_margin": rep["min_margin"], "best_candidate": cand, "best_report": rep, "oob_count": 0}

    cfg = GenerationConfig(
        domain_id="metamaterials", max_calls=4, commons_dir=cdir, lawbook=lawbook, enable_sleep=False, propose_outer=False,
        substrate_recorder_fn=lambda t, c, r, g, work_dir=None: record_episode_to_substrate("metamaterials", t, c, r, solver_dir=sdir, packs_root=packs_stage, provenance={"generation": g}, defer_s_star=True, work_dir=work_dir),
        s_star_committer_fn=lambda p, _g: commit_frontier_updates("metamaterials", p, packs_root=packs_stage),
        claim_committer_fn=lambda p, _g: commit_commons_claims("metamaterials", p, solver_dir=sdir, packs_root=packs_stage),
    )
    recs = run_generations(archive, cfg, num_generations=1, runner_fn=_claiming_runner, per_generation_inputs={1: {"frontier_tasks": [t_oblique]}})
    g1 = recs[0]
    assert g1.commons_phase_locked is True
    assert len(g1.substrate_claims_heard) == 1 and g1.substrate_claims_heard[0]["verdict"] == "admitted"
    # Now oblique TE is governed (`k == 0`) AND its new red_line is seeded in LawBook!
    lb_after = LawBook(sdir, cdir)
    assert compute_local_task_coordinates(t_oblique, lawbook=lb_after, commons_dir=cdir)["k"] == 0
    assert any(c.get("bound") == "solver_oblique_te" for c in lb_after.active("red_line"))


def test_upgrade7_semantic_patch_dedup_and_casebook_bandit_surgery_shift(tmp_path: Path) -> None:
    """Verify semantic AST/DNF Casebook block on variable-renamed dead-end edits + UCB1 bandit surgery shift."""
    base_bytes = {"meta.json": b"{}"}
    v1_bytes = {
        **base_bytes,
        "tools/p1.py": b"def calc(a, b):\n    c = a * 2.0 + b\n    return {'r': c}\n",
        "skills/s1/SKILL.md": b"---\nskill_id: s1\nwhen: eta > 0.3 and k == 0\nfalsify_if: m < -1.0\nprovenance: [t-1]\n---\n## Hypothesis\nRun p1.\n",
    }
    v2_renamed_bytes = {
        **base_bytes,
        "tools/p2_renamed.py": b"def compute_val(freq, thick):\n    \"\"\"Different docstring & print.\"\"\"\n    print('hi', freq)\n    res_v = freq * 9.0 + thick\n    return {'r': res_v}\n",
        "skills/s2_copy/SKILL.md": b"---\nskill_id: s2_copy\nwhen: 0 == k and 0.3 < eta\nfalsify_if: margin < -4.0\nprovenance: [t-9]\n---\n## Hypothesis\nDifferent prose.\n",
    }
    sig1 = compute_semantic_patch_signature(base_bytes, v1_bytes)
    sig2 = compute_semantic_patch_signature(base_bytes, v2_renamed_bytes)
    assert sig1.semantic_digest != "noop" and sig1.semantic_digest == sig2.semantic_digest

    # Verify OuterHarnessOptimizer blocks the renamed/reformatted semantic clone at 0 Oracle cost!
    archive = MetronArchive(tmp_path / "arch_u7")
    v0 = VerifierSnapshot("V0", 0, None)
    init_base_inner_harness(archive, aligned_verifier_digest=v0.digest)
    task = _make_mock_task(tmp_path / "t_u7", "t_u7")
    tv = archive.save_trace("g1_base", "t_u7", trajectory_jsonl="fail\n", certificate={"passed": False, "verdict": "REJECTED_T1_PHYSICS", "domain_id": "metamaterials"}, calls_used=2, max_calls=6)

    calls = [0]

    def _semantic_clone_proposer(cand_dir: Path, _ro: Path, _ctx: Mapping[str, Any]) -> str:
        calls[0] += 1
        if calls[0] == 1:
            (cand_dir / "tools" / "dead_end_v1.py").write_text("def step(a, b):\n    x = a + b * 2.0\n    return {'x': x}\ndef self_test(): return {'passed': True}\n", encoding="utf-8")
            return "First attempt with dead_end_v1"
        (cand_dir / "tools" / "dead_end_renamed.py").write_text("def renamed_fn(u, v):\n    print('debug')\n    y = u + v * 5.0\n    return {'x': y}\ndef self_test(): return {'passed': True}\n", encoding="utf-8")
        return "Completely different summary message for semantic clone"

    opt = OuterHarnessOptimizer(archive, max_repair_attempts=0, proposer_fn=_semantic_clone_proposer)
    p1 = opt.propose_and_preverify(parent_branch_id="base_v0", sub_branch_id="sub_u7_1", trace_view=tv, certificate={"passed": False, "verdict": "REJECTED_T1_PHYSICS"}, task_spec=task, aligned_verifier_digest=v0.digest)
    assert p1.pre_verified is True
    opt.record_casebook_evaluation(p1, adopted_trunk=False, admitted_incubating=False, ratchet_reason="failed_ratchet")

    p2 = opt.propose_and_preverify(parent_branch_id="base_v0", sub_branch_id="sub_u7_2", trace_view=tv, certificate={"passed": False, "verdict": "REJECTED_T1_PHYSICS"}, task_spec=task, aligned_verifier_digest=v0.digest)
    assert p2.pre_verified is False and p2.blocked_by_casebook is True

    # Verify CasebookBanditRouter shifts away from a repeatedly falsified default action (`refine_skill_when_predicate`)
    cb = Casebook(archive.casebook_path)
    for idx in range(3):
        ch = cb.append({
            "kind": "change", "recurring_problem": "skill_not_triggered", "symptom": "miss",
            "change": f"widen_when_{idx}", "motivation": "test", "sources": [{"ref": "t", "evidence": "A"}],
            "expected": {"predictions": ["P"]}, "context": {"domain_id": "metamaterials", "surgery_action": "refine_skill_when_predicate"},
        })
        cb.append({"kind": "outcome", "change_id": ch["id"], "prediction": "P", "verdict": "falsified"})

    rec_surg = CasebookBanditRouter(archive.casebook_path).recommend_surgery(
        "skill_not_triggered", {"action": "refine_skill_when_predicate", "target_substrate": "skills"}, domain_id="metamaterials"
    )
    assert rec_surg["bandit_shifted_from_default"] is True
    assert rec_surg["action"] != "refine_skill_when_predicate"
