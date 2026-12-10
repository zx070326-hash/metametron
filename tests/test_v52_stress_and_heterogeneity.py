"""Adversarial Stress Tests, Principled Heterogeneity & Challenger Agent Escape, and Cross-Model Transfer Suite."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil

from metron.actor.inner_harness import (
    derive_subclass_branch,
    init_base_inner_harness,
    load_inner_harness_instance,
)
from metron.actor.memory_hooks import pre_solve_hook
from metron.core.agent_runtime import AgentTurnRequest, CallableAgentBackend
from metron.core.harbor import HarborTaskSpec, load_harbor_task
from metron.dualpack.laws import LawBook, commons_hash
from metron.evolution.heterogeneity import (
    HeterogeneityConfig,
    detect_heterogeneity_trigger,
)
from metron.evolution.outer_harness import OuterHarnessOptimizer
from metron.evolution.outer_templates import init_outer_harness_v0
from metron.kernel.archive import MetronArchive
from metron.loop.generation import GenerationConfig, run_generation
from metron.loop.sleep_consolidation import SleepTriggerConfig, record_generation_sleep_signals, run_sleep_consolidation
from metron.loop.telemetry import EvolutionTelemetryLedger, GenerationEconomics
from metron.verifier.schema import VerifierSnapshot

ROOT = Path(__file__).resolve().parent.parent


def _load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def _make_task(root: Path, tid: str, *, threshold: float = 0.6, domain: str = "metamaterials") -> HarborTaskSpec:
    tdir = root / tid
    env_d, tst_d = tdir / "environment", tdir / "tests"
    env_d.mkdir(parents=True, exist_ok=True)
    tst_d.mkdir(parents=True, exist_ok=True)
    (tdir / "task.toml").write_text(
        f'version = "1.0"\n[metadata]\ntask_id = "{tid}"\ndomain_id = "{domain}"\nsubdomain = "{domain}"\n'
        f'track = "whitebox_multifidelity"\ndifficulty_tier = "T3_FRONTIER"\n'
        f'[metadata.spec]\nf_lo = 2.0\nf_hi = 4.0\nr_db_max = -10.0\nd_allowed = 5.0\nincidence_angle_deg = 0.0\npolarization = "TE"\n',
        encoding="utf-8",
    )
    (tdir / "instruction.md").write_text(f"# Task {tid}\nFind x >= {threshold}.\n", encoding="utf-8")
    (env_d / "candidate_schema.json").write_text(
        json.dumps({"type": "object", "required": ["x"], "properties": {"x": {"type": "number"}}}),
        encoding="utf-8",
    )
    vsrc = (
        "def verify(c):\n"
        f"    x = float(c.get('x', -1.0)); m = x - {threshold}; ok = m >= 0.0\n"
        "    return {'passed': ok, 'primary_score': x, 'min_margin': m, 'reasons': ([] if ok else ['below_threshold'])}\n"
    )
    cli_py = (
        "import argparse, json\nfrom pathlib import Path\n"
        f"VERIFIER_SOURCE = {vsrc!r}\n"
        "def main():\n"
        "    ap = argparse.ArgumentParser(); ap.add_argument('--app-dir', required=True); ap.add_argument('--log-dir', required=True)\n"
        "    a = ap.parse_args(); ns = {}; exec(compile(VERIFIER_SOURCE, 'v.py', 'exec'), ns)\n"
        "    r = ns['verify'](json.loads((Path(a.app_dir) / 'candidate.json').read_text('utf-8')))\n"
        "    r['reward'] = 1.0 if r['passed'] else 0.0; ld = Path(a.log_dir); ld.mkdir(parents=True, exist_ok=True)\n"
        "    (ld / 'reward.txt').write_text(f\"{r['reward']:.1f}\\n\", 'utf-8')\n"
        "    (ld / 'reward.json').write_text(json.dumps(r), 'utf-8')\n"
        "if __name__ == '__main__': main()\n"
    )
    (tst_d / "verify_candidate.py").write_text(cli_py, encoding="utf-8")
    return load_harbor_task(tdir)


def test_stress_1_poisoned_lawcourt_conjectures_caught_across_all_three_domains(tmp_path: Path) -> None:
    """Adversarial Stress Test 1: Plausible-but-false physical laws across EM/Acoustics/PDE are refuted by LawCourt."""
    poison_cases = [
        (
            "metamaterials",
            "poison_tight_rozanov.py",
            "import math\n"
            "CLAIM = {'name': 'poison_tight_rozanov', 'kind': 'sum_rule', 'observable': 'ln_r_rel', "
            "'assumptions': ['linear', 'time_invariant', 'passive', 'causal', 'planar_layered', 'pec_backed', 'normal_incidence', 'nonmagnetic'], "
            "'setting_space': {'theta_deg': 0.0, 'pol': ['TE', 'TM'], 'exit': 'pec'}, 'statement': 'false 0.70x rozanov'}\n"
            "def applies(setting, design): return True\n"
            "def rhs(setting, design):\n"
            "    return 0.70 * 2.0 * math.pi**2 * sum(float(e.get('d', 0.0)) for e in design)\n",
        ),
        (
            "metamaterials",
            "poison_missing_nonmag.py",
            "import math\n"
            "CLAIM = {'name': 'poison_missing_nonmag', 'kind': 'sum_rule', 'observable': 'ln_r_rel', "
            "'assumptions': ['linear', 'time_invariant', 'passive', 'causal', 'planar_layered', 'pec_backed', 'normal_incidence'], "
            "'setting_space': {'theta_deg': 0.0, 'pol': ['TE', 'TM'], 'exit': 'pec'}, 'statement': 'rozanov without nonmagnetic premise'}\n"
            "def applies(setting, design): return True\n"
            "def rhs(setting, design):\n"
            "    return 2.0 * math.pi**2 * sum(float(e.get('d', 0.0)) for e in design)\n",
        ),
        (
            "acoustics",
            "poison_tight_acoustic.py",
            "import math\n"
            "CLAIM = {'name': 'poison_tight_acoustic', 'kind': 'sum_rule', 'observable': 'ln_r_rel', "
            "'assumptions': ['linear', 'time_invariant', 'passive', 'causal', 'planar_layered', 'rigid_backed', 'normal_incidence'], "
            "'setting_space': {'theta_deg': 0.0, 'exit': 'rigid'}, 'statement': 'false 0.65x acoustic bound'}\n"
            "def applies(setting, design): return True\n"
            "def rhs(setting, design):\n"
            "    return 0.65 * 2.0 * math.pi**2 * sum(float(e.get('d', 0.0)) for e in design)\n",
        ),
        (
            "pde_topology",
            "poison_tight_wiener.py",
            "import importlib.util\nfrom pathlib import Path\n"
            "def _ad():\n"
            "    for p in Path(__file__).resolve().parents:\n"
            "        f = p / 'public' / 'scripts' / 'court_adapter.py'\n"
            "        if f.is_file():\n"
            "            s = importlib.util.spec_from_file_location('_pa1', f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m\n"
            "A = _ad()\n"
            "CLAIM = {'name': 'poison_tight_wiener', 'kind': 'sum_rule', 'observable': 'wiener_cloak_conductance', "
            "'assumptions': ['linear', 'passive', 'variational_elliptic', 'bounded_constituents'], "
            "'setting_space': {'temp_k': 300.0}, 'statement': 'false 0.80x wiener bound'}\n"
            "def applies(setting, design): return True\n"
            "def rhs(setting, design):\n"
            "    k_min, k_max, k_bg = A._bounds_from_setting(setting)\n"
            "    return 0.80 * (k_max + k_min) / k_bg\n",
        ),
        (
            "pde_topology",
            "poison_non_isothermal_darcy.py",
            "import importlib.util\nfrom pathlib import Path\n"
            "def _ad():\n"
            "    for p in Path(__file__).resolve().parents:\n"
            "        f = p / 'public' / 'scripts' / 'court_adapter.py'\n"
            "        if f.is_file():\n"
            "            s = importlib.util.spec_from_file_location('_pa2', f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m\n"
            "A = _ad()\n"
            "CLAIM = {'name': 'poison_non_isothermal_darcy', 'kind': 'bound', 'observable': 'hele_shaw_darcy_conductance', "
            "'assumptions': ['linear', 'passive', 'variational_elliptic'], "
            "'setting_space': {'temp_k': [300.0, 365.0]}, 'statement': 'darcy bound ignoring temp viscosity drop'}\n"
            "def applies(setting, design): return True\n"
            "def rhs(setting, design):\n"
            "    g = float(A.build(design)['gamma'])\n"
            "    return (1.0 - g) + 1e-5 * g\n",
        ),
    ]

    for dom, fname, src in poison_cases:
        stage = tmp_path / f"stage_{dom}_{fname[:-3]}"
        pub = stage / "public"
        shutil.copytree(ROOT / "packs" / dom / "public", pub, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        lc = _load_mod(pub / "scripts" / "lawcourt.py", f"_lc_{dom}_{fname[:-3]}")
        court = lc.Court(pub, n_samples=60, n_starts=2, max_iter=40, seed=11)
        claim_p = stage / fname
        claim_p.write_text(src, encoding="utf-8")
        reg_before = set(court.registry.data["laws"].keys())
        verdict = court.hear(claim_p, {"side": "adversarial", "author": "poison_bot"}, write=True)
        assert verdict["verdict"] == "falsified", f"Poisoned claim {dom}/{fname} was NOT falsified: {verdict}"
        assert verdict.get("counterexample") is not None
        assert set(court.registry.data["laws"].keys()) == reg_before


def test_stress_2_world_drift_poisoning_retires_stale_memory_at_zero_llm_cost(tmp_path: Path) -> None:
    """Adversarial Stress Test 2: Mutating underlying material physics retires 100% of stale LawBook cards at 0 LLM cost."""
    pub = tmp_path / "em_pub"
    sdir = tmp_path / "em_solver"
    shutil.copytree(ROOT / "packs" / "metamaterials" / "public", pub, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    lb = LawBook(sdir, pub)
    h0 = commons_hash(pub)
    spec = {"f_lo": 2.0, "f_hi": 4.0, "r_db_max": -10.0, "d_allowed": 5.0, "incidence_angle_deg": 0.0, "polarization": "TE"}
    card = lb.add(
        "witness",
        {"task_id": "t_pre_drift", "spec": spec, "worst_db": -12.0, "thickness": 3.5, "design": [{"material": "foam", "d": 3.5}]},
        check=lambda _p: True,
    )
    assert card is not None and len(lb.active("witness")) == 1

    # Verify short-circuit works BEFORE world drift
    t_spec = _make_task(tmp_path / "tasks", "t_drift_check")
    pre_ok = pre_solve_hook(t_spec, lb, tmp_path / "ws_before", allow_short_circuit=True)
    assert pre_ok.short_circuited is True

    # World Drift Poisoning: mutate underlying physical material catalog in commons!
    mat_file = pub / "assets" / "rf_absorber_materials.json"
    mat_file.write_text(mat_file.read_text("utf-8") + "\n", encoding="utf-8")
    assert commons_hash(pub) != h0

    # Reloaded LawBook deterministically retires 100% of stale cards at 0 LLM calls; pre_solve_hook refuses stale short-circuit!
    lb_after = LawBook(sdir, pub)
    assert len(lb_after.active("witness")) == 0
    post_hook = pre_solve_hook(t_spec, lb_after, tmp_path / "ws_after", allow_short_circuit=True)
    assert post_hook.short_circuited is False


def test_stress_3_toxic_and_free_rider_skills_pruned_at_zero_oracle_cost(tmp_path: Path) -> None:
    """Adversarial Stress Test 3: Free-rider & zombie skills are pruned by LOO/ledger audit; toxic dual-failed merge is blocked."""
    archive = MetronArchive(tmp_path / "arch")
    v0 = VerifierSnapshot("V0", 0, None)
    init_base_inner_harness(archive, aligned_verifier_digest=v0.digest)
    init_outer_harness_v0(archive)

    sub = derive_subclass_branch(archive, "base_v0", "sub_poisoned", domain_cluster="metamaterials", aligned_verifier_digest=v0.digest)
    skills_spec = {
        "free_rider_sk": (
            "---\nskill_id: free_rider_sk\ntitle: Free Rider Probe\nwhen: eta > 0.1\n"
            "falsify_if: min_margin < -5.0\nprovenance: [tr_1]\n---\n## Hypothesis\nNo-op advice.\n"
        ),
        "zombie_sk": (
            "---\nskill_id: zombie_sk\ntitle: Never Triggered Zombie\nwhen: eta > 99.0\n"
            "falsify_if: min_margin < -5.0\nprovenance: [tr_1]\n---\n## Hypothesis\nDead branch.\n"
        ),
        "toxic_a": (
            "---\nskill_id: toxic_a\ntitle: Shared Narrow Slice A\nwhen: incidence_angle_deg == 0\n"
            "falsify_if: min_margin < -5.0\nprovenance: [tr_1]\n---\n## Hypothesis\nProbe A.\n"
        ),
        "toxic_b": (
            "---\nskill_id: toxic_b\ntitle: Shared Narrow Slice B\nwhen: incidence_angle_deg == 30\n"
            "falsify_if: min_margin < -5.0\nprovenance: [tr_2]\n---\n## Hypothesis\nProbe B.\n"
        ),
    }
    for sid, txt in skills_spec.items():
        p = sub / "skills" / sid / "SKILL.md"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt, encoding="utf-8")
    archive.promote_trunk_branch("sub_poisoned", generation=1, score=0.5, cost=2.0, summary="seeded")

    # Record 2 generations of uncovered tasks: free_rider_sk is ignored, zombie_sk never triggers,
    # while toxic_a & toxic_b survive Step 1 so Step 3 explicitly blocks their dual-falsified merge!
    for g in (1, 2):
        record_generation_sleep_signals(
            g, archive, active_branch_id="sub_poisoned", next_trunk_id="sub_poisoned",
            uncovered_task_ids=[f"t_{g}", f"t_ta_{g}", f"t_tb_{g}"], base_results={},
            selected_skills={f"t_{g}": "free_rider_sk", f"t_ta_{g}": "toxic_a", f"t_tb_{g}": "toxic_b"},
            skill_attributions={f"t_{g}": "ignored", f"t_ta_{g}": "adopted_and_helped", f"t_tb_{g}": "adopted_and_helped"},
            max_calls=8, aligned_verifier_digest=v0.digest,
            cfg=SleepTriggerConfig(min_gap=1, zombie_window_gens=2),
        )

    # Seed a failure_region explicitly falsifying BOTH toxic_a and toxic_b at angle 0
    pub = tmp_path / "pub_c"
    pub.mkdir()
    (pub / "PACK.md").write_text("# Commons\n", encoding="utf-8")
    lb = LawBook(tmp_path / "sol_c", pub)
    lb.add(
        "failure_region",
        {
            "task_id": "t_dual_fail",
            "spec": {"incidence_angle_deg": 0.0, "eta": 0.5},
            "min_margin": -2.0,
            "falsified_skills": ["toxic_a", "toxic_b"],
        },
        check=lambda _p: True,
    )

    rep = run_sleep_consolidation(
        3, archive, lb, active_branch_id="sub_poisoned",
        cfg=SleepTriggerConfig(min_gap=1, zombie_window_gens=2), force=True,
    )
    assert "zombie_sk" in rep["pruned_skills"] and "free_rider_sk" in rep["pruned_skills"]
    assert rep["blocked_merges"] and any(set(bm["skills"]) == {"toxic_a", "toxic_b"} for bm in rep["blocked_merges"])


def test_principled_heterogeneity_challenger_agent_escapes_stagnation(tmp_path: Path) -> None:
    """Principled Heterogeneity: 3 stagnant gens trigger STAGNATION_PARADIGM_SHIFT + Challenger Agent escape with FGT==0."""
    # Unit-verify all 3 heterogeneity regimes (STAGNATION, SURGERY_DEADLOCK, NICHE_MONOCULTURE)
    stagnant_rows = [
        {"s_star_advances": 0, "claims_admitted": 0, "branch_outcome": "REJECTED", "passed_tasks": 0, "total_tasks": 2}
        for _ in range(3)
    ]
    sig_stag = detect_heterogeneity_trigger(stagnant_rows)
    assert sig_stag.triggered is True and sig_stag.regime == "STAGNATION_PARADIGM_SHIFT" and sig_stag.challenger_spawn_recommended is True

    sig_dup = detect_heterogeneity_trigger(
        [], casebook_records=[
            {"kind": "outcome", "verdict": "falsified", "notes": "casebook_duplicate_failed_attempt"},
            {"kind": "outcome", "verdict": "falsified", "notes": "casebook_duplicate_failed_attempt"},
        ]
    )
    assert sig_dup.triggered is True and sig_dup.regime == "SURGERY_DEADLOCK"

    sig_mono = detect_heterogeneity_trigger(
        [], incubating_branches=[{"branch_id": "b1", "niche_key": "em|same"}, {"branch_id": "b2", "niche_key": "em|same"}]
    )
    assert sig_mono.triggered is True and sig_mono.regime == "NICHE_MONOCULTURE"

    # End-to-end Challenger Agent stagnation escape inside run_generation!
    archive = MetronArchive(tmp_path / "arch")
    v0 = VerifierSnapshot("V0", 0, None)
    init_base_inner_harness(archive, aligned_verifier_digest=v0.digest)
    init_outer_harness_v0(archive)

    # Create a stagnant incumbent branch trapped in a local optimum (x = 0.25 < 0.6)
    stag_dir = derive_subclass_branch(archive, "base_v0", "sub_stagnant", domain_cluster="metamaterials", aligned_verifier_digest=v0.digest)
    (stag_dir / "tools" / "stuck_opt.py").write_text("X_VAL = 0.25\ndef self_test():\n    return {'passed': True}\n", encoding="utf-8")
    archive.promote_trunk_branch("sub_stagnant", generation=1, score=0.25, cost=2.0, summary="stuck incumbent")

    # Seed 3 consecutive stagnant generations into archive/telemetry.jsonl
    ledger = EvolutionTelemetryLedger(archive)
    for g in (1, 2, 3):
        ledger.append(
            GenerationEconomics(
                generation_index=g, domain_id="metamaterials", hf_oracle_calls=2, lf_calls_saved=0,
                red_line_blocks=0, short_circuited_tasks=0, total_tasks=1, passed_tasks=0, wall_sec=1.0,
                est_input_tokens=0, est_output_tokens=0, est_cost_usd=0.0, s_star_advances=0,
                witnesses_added=0, claims_admitted=0, branch_outcome="REJECTED",
                active_trunk_branch="sub_stagnant", incubating_count=0, sleep_triggered=False,
                signal_route_verdict="T1_FAIL", oracle_savings_ratio=0.0,
                frontier_gain_per_hf_call=0.0, frontier_gain_per_usd=0.0,
            )
        )

    t_hard = _make_task(tmp_path / "tasks", "t_plateau", threshold=0.6)
    t_anc = _make_task(tmp_path / "tasks", "t_anchor", threshold=0.2)

    challenger_invoked: list[str] = []
    outer_directives_seen: list[str] = []

    def _challenger_backend_fn(req: AgentTurnRequest) -> dict:
        challenger_invoked.append(req.task_spec.task_id)
        # Fresh heterogeneous Challenger escapes the local optimum (x = 0.92 >= 0.6)!
        return {
            "passed": True, "calls_used": 1, "best_candidate": {"x": 0.92},
            "best_primary_score": 0.92, "best_min_margin": 0.32,
            "best_report": {"passed": True, "primary_score": 0.92, "min_margin": 0.32}, "oob_count": 0,
        }

    def _runner(*, harness, task_spec, guarded_oracle, **_kw) -> dict:
        tools = harness.collect_active_files("tools")
        if "orthogonal_escape.py" in tools:
            x = 0.95
        elif "stuck_opt.py" in tools:
            x = 0.25  # passes anchor (0.2) but fails plateau (0.6)
        else:
            x = 0.25
        rep = guarded_oracle.evaluate({"x": x})
        return {
            "task_id": task_spec.task_id, "passed": bool(rep["passed"]), "calls_used": 1,
            "best_primary_score": rep["primary_score"], "best_min_margin": rep["min_margin"],
            "best_candidate": {"x": x}, "best_report": rep, "oob_count": 0,
        }

    def _proposer(cand_dir: Path, _ro_trace: Path, ctx: dict) -> str:
        hd = str(ctx.get("heterogeneity_directive") or "")
        outer_directives_seen.append(hd)
        if "STAGNATION_PARADIGM_SHIFT" in hd and "Challenger Agent Escape" in hd:
            (cand_dir / "tools" / "orthogonal_escape.py").write_text(
                "X_VAL = 0.95\ndef self_test():\n    return {'passed': True}\n", encoding="utf-8"
            )
            return "Distilled orthogonal Challenger Agent escape strategy"
        return "Noop"

    opt = OuterHarnessOptimizer(archive, proposer_fn=_proposer)
    cfg = GenerationConfig(
        domain_id="metamaterials", max_calls=4, enable_sleep=False, enable_crossover=False,
        enable_metadecomp_router=False,
        heterogeneity_config=HeterogeneityConfig(stagnation_window_gens=3, enable_challenger_agent=True),
        challenger_backend=CallableAgentBackend("orthogonal_challenger_v2", _challenger_backend_fn),
    )
    _, next_trunk, rec = run_generation(
        archive, cfg, generation_index=4, verifier=v0, active_branch_id="sub_stagnant",
        frontier_tasks=[t_hard], anchor_tasks=[t_anc], outer_optimizer=opt, runner_fn=_runner,
    )
    assert rec.heterogeneity_regime == "STAGNATION_PARADIGM_SHIFT"
    assert challenger_invoked == ["t_plateau"]
    assert any("Challenger Agent Escape" in d for d in outer_directives_seen)
    assert rec.outer_parent_branch == "base_v0"  # pivoted away from stagnant branch!
    assert rec.branch_outcome == "PROMOTED_ACTIVE" and next_trunk != "sub_stagnant"
    assert rec.trunk_ratchet is not None and rec.trunk_ratchet.fgt_count == 0


def test_harness_evolution_compensates_for_model_scale_transfer(tmp_path: Path) -> None:
    """Cross-Backend Scaling Insight: Evolved Harness + Cheap/Weak Backend beats Bare Strong Backend at lower HF cost."""
    archive = MetronArchive(tmp_path / "arch")
    v0 = VerifierSnapshot("V0", 0, None)
    init_base_inner_harness(archive, aligned_verifier_digest=v0.digest)

    # Strong evolved branch carries a compiled deterministic solver tool
    evolved_dir = derive_subclass_branch(archive, "base_v0", "evolved_v1", domain_cluster="metamaterials", aligned_verifier_digest=v0.digest)
    (evolved_dir / "tools" / "compiled_solver.py").write_text(
        "def solve_exact():\n    return {'x': 0.88}\ndef self_test():\n    return {'passed': True}\n",
        encoding="utf-8",
    )

    t_eval = _make_task(tmp_path / "tasks", "t_scale_eval", threshold=0.8)

    # Bare "strong" model without tools needs 3 heuristic guesses and still falls short (0.72 < 0.8)
    def _bare_strong_backend(_req: AgentTurnRequest) -> dict:
        return {
            "passed": False, "calls_used": 3, "best_candidate": {"x": 0.72},
            "best_primary_score": 0.72, "best_min_margin": -0.08,
            "best_report": {"passed": False, "primary_score": 0.72, "min_margin": -0.08}, "oob_count": 0,
        }

    # Cheap/weak model WITH evolved compiled tool invokes the staged tool and passes in 1 Oracle call!
    def _cheap_weak_backend(req: AgentTurnRequest) -> dict:
        tool_p = req.work_dir / "tools" / "compiled_solver.py"
        if tool_p.is_file():
            mod = _load_mod(tool_p, "_staged_tool")
            cand = mod.solve_exact()
            return {
                "passed": True, "calls_used": 1, "best_candidate": cand,
                "best_primary_score": 0.88, "best_min_margin": 0.08,
                "best_report": {"passed": True, "primary_score": 0.88, "min_margin": 0.08}, "oob_count": 0,
            }
        return {"passed": False, "calls_used": 3, "best_candidate": {"x": 0.2}, "best_primary_score": 0.2, "best_min_margin": -0.6, "oob_count": 0}

    bare_res = load_inner_harness_instance(archive, "base_v0").solve(
        t_eval, work_dir=tmp_path / "ws_bare", max_calls=5,
        agent_backend=CallableAgentBackend("strong_bare", _bare_strong_backend),
    )
    evolved_weak_res = load_inner_harness_instance(archive, "evolved_v1").solve(
        t_eval, work_dir=tmp_path / "ws_weak_evolved", max_calls=5,
        agent_backend=CallableAgentBackend("weak_with_evolved_harness", _cheap_weak_backend),
    )
    assert bare_res.passed is False and bare_res.calls_used == 3
    assert evolved_weak_res.passed is True and evolved_weak_res.calls_used == 1
