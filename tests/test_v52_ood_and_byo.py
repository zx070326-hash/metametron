"""End-to-End Verification for BYO-Task External Code-Artifact Streams & Zero-Shot Universal Meta-Coordinates."""
from __future__ import annotations

import json
from pathlib import Path

from metron.actor.inner_harness import (
    derive_subclass_branch,
    init_base_inner_harness,
    load_inner_harness_instance,
)
from metron.actor.memory_hooks import compute_local_task_coordinates
from metron.actor.meta_coords import (
    UNIVERSAL_META_COORD_KEYS,
    extract_universal_meta_coords,
    is_universal_meta_when_predicate,
)
from metron.core.external_tasks import (
    ActiveCurriculumSampler,
    load_external_harbor_stream,
)
from metron.core.harbor import BudgetedHarborOracle, HarborTaskSpec
from metron.kernel.archive import MetronArchive
from metron.loop.sleep_consolidation import SleepTriggerConfig, run_sleep_consolidation
from metron.verifier.schema import VerifierSnapshot


def _write_external_code_harbor_task(root: Path, tid: str, *, target_len: int, max_ops: int) -> Path:
    """Create a completely external, LawCourt-free Harbor v1.0 code-artifact task verifying `/app/solution.py`."""
    tdir = root / tid
    env_d, tst_d = tdir / "environment", tdir / "tests"
    env_d.mkdir(parents=True, exist_ok=True)
    tst_d.mkdir(parents=True, exist_ok=True)
    (tdir / "task.toml").write_text(
        f'version = "1.0"\n[metadata]\ntask_id = "{tid}"\ndomain_id = "algorithmic_kernel"\n'
        f'subdomain = "algorithmic_kernel"\ntrack = "blackbox_discovery"\ndifficulty_tier = "T3_OOD"\n'
        f'tags = ["algorithm", "code", "kernel"]\n[metadata.spec]\ntarget_len = {target_len}\nmax_ops = {max_ops}\n',
        encoding="utf-8",
    )
    (tdir / "instruction.md").write_text(
        f"# External Code Kernel Task (`{tid}`)\n"
        f"Provide Python source (`code` -> `/app/solution.py`) defining `def fast_sort(arr):` that sorts a list of "
        f"`{target_len}` ints in `<= {max_ops}` comparison ops.\n",
        encoding="utf-8",
    )
    (env_d / "candidate_schema.json").write_text(
        json.dumps(
            {
                "type": "object",
                "required": ["code"],
                "properties": {
                    "code": {"type": "string"},
                    "filename": {"type": "string"},
                },
            }
        ),
        encoding="utf-8",
    )
    verify_py = (
        "import argparse, importlib.util, json\n"
        "from pathlib import Path\n"
        f"TARGET_LEN, MAX_OPS = {target_len}, {max_ops}\n"
        "class _Cmp(int):\n"
        "    ops = 0\n"
        "    def __lt__(self, o): _Cmp.ops += 1; return int(self) < int(o)\n"
        "    def __le__(self, o): _Cmp.ops += 1; return int(self) <= int(o)\n"
        "    def __gt__(self, o): _Cmp.ops += 1; return int(self) > int(o)\n"
        "    def __ge__(self, o): _Cmp.ops += 1; return int(self) >= int(o)\n"
        "def main():\n"
        "    ap = argparse.ArgumentParser(); ap.add_argument('--app-dir', required=True); ap.add_argument('--log-dir', required=True)\n"
        "    a = ap.parse_args(); sol = Path(a.app_dir) / 'solution.py'; ld = Path(a.log_dir); ld.mkdir(parents=True, exist_ok=True)\n"
        "    rep = {'passed': False, 'reward': 0.0, 'primary_score': -10.0, 'min_margin': -1.0, 'reasons': ['missing solution.py']}\n"
        "    if sol.is_file():\n"
        "        sp = importlib.util.spec_from_file_location('_sol', str(sol)); mod = importlib.util.module_from_spec(sp); sp.loader.exec_module(mod)\n"
        "        arr = [_Cmp((i * 17 + 5) % TARGET_LEN) for i in range(TARGET_LEN)]\n"
        "        _Cmp.ops = 0\n"
        "        out = mod.fast_sort(list(arr))\n"
        "        sorted_ok = ([int(x) for x in out] == sorted(int(x) for x in arr))\n"
        "        ops = _Cmp.ops\n"
        "        margin = float(MAX_OPS - ops) / float(max(1, MAX_OPS)) if sorted_ok else -1.0\n"
        "        ok = bool(sorted_ok and ops <= MAX_OPS)\n"
        "        rep = {'passed': ok, 'reward': (1.0 if ok else 0.0), 'primary_score': round(1.0 - ops / max(1, MAX_OPS), 4), 'min_margin': round(margin, 4), 'metrics': {'ops': ops}, 'reasons': ([] if ok else [f'ops={ops} > {MAX_OPS}'])}\n"
        "    (ld / 'reward.txt').write_text(f\"{rep['reward']:.1f}\\n\", 'utf-8')\n"
        "    (ld / 'reward.json').write_text(json.dumps(rep), 'utf-8')\n"
        "if __name__ == '__main__': main()\n"
    )
    (tst_d / "verify_candidate.py").write_text(verify_py, encoding="utf-8")
    return tdir


def test_byo_external_code_artifact_stream_and_active_curriculum(tmp_path: Path) -> None:
    """Cut 1: External LawCourt-free BYO Harbor code-artifact stream runs multi-gen evolution & curriculum cleanly."""
    from pipelines.run_generation import run_generation_pipeline

    stream_dir = tmp_path / "external_code_stream"
    _write_external_code_harbor_task(stream_dir, "kern_01_n32", target_len=32, max_ops=220)
    _write_external_code_harbor_task(stream_dir, "kern_02_n48", target_len=48, max_ops=360)
    _write_external_code_harbor_task(stream_dir, "kern_03_n64", target_len=64, max_ops=520)

    loaded = load_external_harbor_stream(stream_dir)
    assert len(loaded) == 3 and all(t.domain_id == "algorithmic_kernel" for t in loaded)

    # Direct BudgetedHarborOracle test: bubble sort fails (O(n^2) ops), Timsort/mergesort passes via staged /app/solution.py!
    bubble_code = (
        "def fast_sort(a):\n"
        "    a = list(a)\n"
        "    for i in range(len(a)):\n"
        "        for j in range(len(a) - 1):\n"
        "            if a[j] > a[j + 1]: a[j], a[j + 1] = a[j + 1], a[j]\n"
        "    return a\n"
    )
    fast_code = "def fast_sort(a):\n    return sorted(a)\n"

    oracle = BudgetedHarborOracle(loaded[0], max_oracle_calls=4)
    r_slow = oracle.evaluate({"code": bubble_code})
    assert r_slow["passed"] is False and r_slow["min_margin"] < 0
    r_fast = oracle.evaluate({"code": fast_code})
    assert r_fast["passed"] is True and r_fast["min_margin"] >= 0

    # ActiveCurriculumSampler prioritizes boundary unsolved tasks & graduates solved anchors
    sampler = ActiveCurriculumSampler(loaded)
    b1 = sampler.select_batch(1, n_tasks=2)
    assert len(b1) == 2
    sampler.record_outcome(b1[0].task_id, passed=True, min_margin=0.25)
    sampler.record_outcome(b1[1].task_id, passed=False, min_margin=-0.05)
    b2 = sampler.select_batch(2, n_tasks=2)
    assert b1[1].task_id in [t.task_id for t in b2]  # boundary unsolved stays prioritized
    assert [t.task_id for t in sampler.solved_anchors()] == [b1[0].task_id]

    # Full multi-generation run_generation_pipeline on external --task-stream (ZERO LawCourt!)
    def _code_proposer(cand_dir: Path, _ro_trace: Path, _ctx: dict) -> str:
        (cand_dir / "tools" / "merge_kernel.py").write_text(
            "CODE = 'def fast_sort(a):\\n    return sorted(a)\\n'\n"
            "def self_test():\n    return {'passed': True}\n",
            encoding="utf-8",
        )
        return "Synthesized O(n log n) merge_kernel tool"

    def _code_runner(*, harness, task_spec, guarded_oracle, **_kw) -> dict:
        has_tool = "merge_kernel.py" in harness.collect_active_files("tools")
        cand = {"code": fast_code if has_tool else bubble_code}
        rep = guarded_oracle.evaluate(cand)
        return {
            "task_id": task_spec.task_id, "passed": bool(rep["passed"]), "calls_used": 1,
            "best_primary_score": rep["primary_score"], "best_min_margin": rep["min_margin"],
            "best_candidate": cand, "best_report": rep, "oob_count": 0,
        }

    out_dir = tmp_path / "byo_run"
    rep = run_generation_pipeline(
        task_stream=stream_dir, generations=2, tasks_per_gen=2, seed=0,
        max_calls=4, out_dir=out_dir, dry_run=False,
        runner_fn=_code_runner, proposer_fn=_code_proposer,
    )
    assert rep["ok"] is True and rep["domain"] == "algorithmic_kernel"
    assert rep["commons_phase_locked"] is True
    assert rep["final_trunk_branch"] != "base_v0"
    assert rep["empirical_summary"]["solved_count"] >= 2


def test_universal_meta_coords_and_zero_shot_ood_meta_skill_promotion(tmp_path: Path) -> None:
    """Cut 2: Universal meta-coordinates enable Sleep Step 4 Meta-Skill promotion & Zero-Shot OOD triggering."""
    # Verify universal meta-coordinate extraction & strict domain-decoupling gate
    stream_dir = tmp_path / "ood_stream"
    _write_external_code_harbor_task(stream_dir, "ood_kern_01", target_len=32, max_ops=220)
    ood_task = load_external_harbor_stream(stream_dir)[0]

    u_coords = extract_universal_meta_coords(ood_task, max_calls=8, history_margins=[-1.0, -0.3, -0.9])
    assert set(u_coords) == UNIVERSAL_META_COORD_KEYS
    assert u_coords["has_code_artifact"] is True and u_coords["schema_dim"] == 2 and u_coords["landscape_roughness"] > 0.0

    # Local coordinates on OOD task (with zero LawCourt) still expose all universal meta-coordinates!
    local_coords = compute_local_task_coordinates(ood_task)
    assert local_coords["has_code_artifact"] is True and local_coords["schema_dim"] == 2

    assert is_universal_meta_when_predicate("has_code_artifact and budget_pressure >= 0.1")[0] is True
    assert is_universal_meta_when_predicate("has_continuous and schema_dim >= 2")[0] is True
    assert is_universal_meta_when_predicate("eta > eta_cov and incidence_angle_deg >= 30")[0] is False

    # Sleep Step 4 promotes universal-meta-coord SKILL.md verified across >= 2 domains into base_v0/skills/
    # while REJECTING domain-specific SKILL.md referencing physics coordinates or domain tokens!
    archive = MetronArchive(tmp_path / "arch")
    v0 = VerifierSnapshot("V0", 0, None)
    init_base_inner_harness(archive, aligned_verifier_digest=v0.digest)

    sub = derive_subclass_branch(archive, "base_v0", "sub_g1_multi", domain_cluster="metamaterials", aligned_verifier_digest=v0.digest)
    universal_sk_md = (
        "---\n"
        "skill_id: universal_budget_bisect\n"
        "title: Universal Budget-Aware Bisection Probe\n"
        "when: schema_dim >= 1 and budget_pressure > 0.0\n"
        "falsify_if: min_margin < -10.0\n"
        "provenance: [trace_em_01, trace_ac_01]\n"
        "---\n"
        "## Hypothesis\n"
        "Bracket active constraints with two boundary probes before refining locally; unbind on `falsify_if`.\n"
    )
    domain_sk_md = (
        "---\n"
        "skill_id: ferrite_em_slice\n"
        "title: Ferrite Absorber Narrow Slice\n"
        "when: eta > eta_cov\n"
        "falsify_if: min_margin < -5.0\n"
        "provenance: [trace_em_01]\n"
        "---\n"
        "## Hypothesis\n"
        "Insert a ferrite layer for electromagnetic reflection reduction.\n"
    )
    for sid, txt in (("universal_budget_bisect", universal_sk_md), ("ferrite_em_slice", domain_sk_md)):
        p = sub / "skills" / sid / "SKILL.md"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt, encoding="utf-8")
    archive.promote_trunk_branch("sub_g1_multi", generation=1, score=1.0, cost=2.0, summary="promoted")

    # Stage accepted passing traces across 2 distinct domains (`metamaterials` + `acoustics`) carrying both skills
    for dom, tid in (("metamaterials", "t_em_01"), ("acoustics", "t_ac_01")):
        w = tmp_path / f"ws_{dom}"
        for sid, txt in (("universal_budget_bisect", universal_sk_md), ("ferrite_em_slice", domain_sk_md)):
            p = w / "skills" / sid / "SKILL.md"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(txt, encoding="utf-8")
        archive.save_trace(
            "g1_base", tid, trajectory_jsonl="ok\n", mcp_ledger_jsonl="",
            certificate={"passed": True, "domain_id": dom, "calls_used": 2, "max_calls": 8},
            workspace_dir=w, calls_used=2, max_calls=8,
        )

    sleep_rep = run_sleep_consolidation(
        2, archive, active_branch_id="sub_g1_multi",
        cfg=SleepTriggerConfig(min_gap=1, meta_min_families=2), force=True,
    )
    assert "skills/universal_budget_bisect/SKILL.md" in sleep_rep["promoted_meta_skills"]
    assert "skills/ferrite_em_slice" in sleep_rep["rejected_meta_assets"]

    # Zero-Shot OOD Transfer Verification: fresh `base_v0` automatically selects the promoted universal Meta-Skill
    # on a brand-new unseen OOD domain (`algorithmic_kernel` code-artifact task) on Generation 1!
    base_inst = load_inner_harness_instance(archive, "base_v0")
    selected = base_inst.select_skill_for_task(ood_task)
    assert selected is not None and selected.skill_id == "universal_budget_bisect"
