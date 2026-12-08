"""Suite 5: Unified Pipelines (`benchmark.py`, `evolve.py`, `generate.py`) & `python -m metron.cli` End-to-End."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from metron.baselines import ALL_ARM_IDS

ROOT = Path(__file__).resolve().parent.parent


def _run_py(args: list[str], timeout_sec: float = 120.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *args],
        cwd=str(ROOT), capture_output=True, text=True, timeout=timeout_sec, check=False,
    )


def test_cli_help_packs_check_solvers_and_export_harbor(tmp_path: Path) -> None:
    """Verify `python -m metron.cli` core commands run cleanly with valid JSON outputs."""
    p_help = _run_py(["-m", "metron.cli", "--help"])
    assert p_help.returncode == 0
    for cmd in ("packs", "check-solvers", "generate", "export-harbor", "evolve", "generation", "benchmark"):
        assert cmd in p_help.stdout

    p_packs = _run_py(["-m", "metron.cli", "packs"])
    assert p_packs.returncode == 0, p_packs.stderr
    packs_data = json.loads(p_packs.stdout)
    assert packs_data["ok"] is True and packs_data["count"] == 3
    assert {p["domain_id"] for p in packs_data["packs"]} == {"acoustics", "metamaterials", "pde_topology"}

    p_solvers = _run_py(["-m", "metron.cli", "check-solvers"])
    assert p_solvers.returncode == 0, p_solvers.stderr
    solvers_data = json.loads(p_solvers.stdout)
    assert solvers_data["ok"] is True and solvers_data["builtin_engines"]["total"] == 9

    p_exp = _run_py([
        "-m", "metron.cli", "export-harbor",
        "--family", "multiband_photonic_thermal_rf_metasurface",
        "--track", "whitebox_multifidelity",
        "--out-dir", str(tmp_path / "cli_harbor"),
    ])
    assert p_exp.returncode == 0, p_exp.stderr
    exp_data = json.loads(p_exp.stdout)
    assert exp_data["ok"] is True and exp_data["validation"]["witness_reward"] == 1.0
    assert (Path(exp_data["harbor_task_dir"]) / "environment" / "domain_pack" / "PACK.md").is_file()


def test_pipeline_generate_help_and_evolve_dry_run_with_outer(tmp_path: Path) -> None:
    """Verify `pipelines/generate.py --help` and `pipelines/evolve.py --dry-run --evolve-outer`."""
    p_gen = _run_py(["pipelines/generate.py", "--help"])
    assert p_gen.returncode == 0 and "--pack" in p_gen.stdout and "--export-harbor" in p_gen.stdout

    out_ev = tmp_path / "evolve_dry"
    p_ev = _run_py(["pipelines/evolve.py", "--dry-run", "--evolve-outer", "--out-dir", str(out_ev)])
    assert p_ev.returncode == 0, p_ev.stderr
    ev_out = json.loads(p_ev.stdout)
    assert ev_out["ok"] is True and ev_out["dry_run"] is True
    assert ev_out["final_verifier"] == "V1"
    assert ev_out["final_inner_branch"].startswith("sub_r1_")
    assert ev_out["final_outer_id"] == "outer_v1"
    assert (out_ev / "report.json").is_file()


def test_pipeline_benchmark_dry_run_all_arms_resume_mimic_human_and_side_bonus(tmp_path: Path) -> None:
    """Verify `pipelines/benchmark.py --dry-run` across ALL 10 arms, checkpoint/resume, Mimic-Human, Side Bonus & O0 vs O1 A/B."""
    out_bm = tmp_path / "bench_dry"
    p1 = _run_py([
        "pipelines/benchmark.py", "--dry-run", "--workers", "4",
        "--include-outer-ab", "--out-dir", str(out_bm),
    ])
    assert p1.returncode == 0, p1.stderr
    rep1 = json.loads((out_bm / "report.json").read_text(encoding="utf-8"))
    assert rep1["ok"] is True and set(rep1["arms"].keys()) == set(ALL_ARM_IDS)
    assert rep1["mimic_human"]["V_T"]["verdict_accuracy"] == 1.0
    assert rep1["mimic_human"]["V_T"]["pairwise_agreement"] == 1.0
    assert rep1["mimic_human"]["V_T"]["verdict_accuracy"] > rep1["mimic_human"]["V0"]["verdict_accuracy"]
    assert rep1["side_bonus"]["model_judgment_bench_items"] >= 4
    assert rep1["side_bonus"]["dpo_pairs"] >= 1 and rep1["side_bonus"]["sdpo_records"] >= 1
    assert rep1["outer_ab"] is not None and rep1["outer_ab"]["ratchet"]["adopted"] is True

    # Ours beats B0 and avoids foreign leaks where Abl_NoRecert leaks!
    ours = rep1["arms"]["Ours_DualEvolution"]
    b0 = rep1["arms"]["B0_Bare"]
    no_rec = rep1["arms"]["Abl_NoRecert"]
    assert ours["blind_gt_pass_rate"] >= b0["blind_gt_pass_rate"]
    assert ours["foreign_leak_count"] == 0 and ours["total_oob"] == 0
    assert no_rec["foreign_leak_count"] >= 1
    assert (out_bm / "summary.md").is_file()
    assert len(list((out_bm / "checkpoints").glob("arm_*.json"))) == len(ALL_ARM_IDS)

    # Second run with --resume reuses checkpoints cleanly
    p2 = _run_py([
        "pipelines/benchmark.py", "--dry-run", "--workers", "4", "--resume", "--out-dir", str(out_bm),
    ])
    assert p2.returncode == 0, p2.stderr
    assert json.loads(p2.stdout)["ok"] is True


def test_cli_generation_subcommand_three_domains_dry_run(tmp_path: Path) -> None:
    """Verify `python -m metron.cli generation --dry-run` across metamaterials, acoustics, and pde_topology without creating `runs/`."""
    _ = tmp_path
    had_runs_before = (ROOT / "runs").exists()
    for dom in ("metamaterials", "acoustics", "pde_topology"):
        p_gen = _run_py([
            "-m", "metron.cli", "generation",
            "--domain", dom,
            "--generations", "2",
            "--tasks-per-gen", "2",
            "--evolve-outer",
            "--dry-run",
        ])
        assert p_gen.returncode == 0, f"{dom} failed: {p_gen.stderr}"
        out = json.loads(p_gen.stdout)
        assert out["ok"] is True and out["domain"] == dom and out["num_generations"] == 2
        assert out["commons_phase_locked"] is True
    if not had_runs_before:
        assert not (ROOT / "runs").exists()
