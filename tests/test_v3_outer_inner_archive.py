"""Comprehensive Unit & Integration Suite for Metron v3 Milestone 1 Architecture.

Verifies all 4 architectural layers cleanly & deterministically (0 live API calls):
  1. Layer 0 (`metron.kernel.archive`): `MetronArchive` lineage tree, raw trace storage,
     versioned `verifiers/v*/` archival, and immutable TCB ratchets (`FGT == 0`, `OOB == 0`).
  2. Layer 2 (`metron.actor.inner_harness`): Real general `BaseInnerHarness` (A0),
     real Python OO-Harness multi-level subclassing & composition, white-box diffing,
     and MetaDecomp low-coverage / stale-verifier fallback to clean `base_v0`.
  3. Layer 3 (`metron.evolution.outer_harness`): Editable `outer_v0/`, VERSE 0-Oracle
     pre-verification (`replay_check.py`) rejecting broken/oversized/OOB/non-subclassing
     edits and accepting clean repaired edits with historical trace replay.
  4. End-to-End Closed Loop: Signal 1 (`CodexVerifierCompiler` -> `t2_checkers/*.py`),
     MetaDecomp `reproject_and_recertify` (`V0 -> V1` verdict flip + `STALE` marking),
     Signal 2 OO subclass evolution, white-box diff, and `run_milestone1_evolution`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from metron.actor.inner_harness import (
    derive_subclass_branch,
    diff_inner_branches,
    init_base_inner_harness,
    load_inner_harness_instance,
    route_inner_harness,
)
from metron.baselines.harbor_wrappers import HarborTaskSpec, load_harbor_task
from metron.cli import build_parser
from metron.evolution.outer_harness import (
    CodexVerifierCompiler,
    OuterHarnessOptimizer,
    reproject_and_recertify,
)
from metron.evolution.outer_templates import (
    init_outer_harness_v0,
    load_router_policy_module,
    run_verse_pre_verify,
)
from metron.kernel.archive import (
    LineageRecord,
    MetronArchive,
    check_inner_ratchet,
    check_outer_meta_ratchet,
)
from metron.verifier.executable_taste import ExecutableTasteChecker
from metron.verifier.schema import CandidateRecord, HumanFeedback, VerifierSnapshot
from pipelines.run_metron_evolve import run_milestone1_evolution


def _make_harbor_task(
    root: Path,
    *,
    task_id: str,
    domain_id: str,
    target_val: float = 0.75,
    schema_props: Mapping[str, Any] | None = None,
) -> HarborTaskSpec:
    tdir = root / task_id
    env_dir = tdir / "environment"
    tests_dir = tdir / "tests"
    env_dir.mkdir(parents=True, exist_ok=True)
    tests_dir.mkdir(parents=True, exist_ok=True)
    props = dict(
        schema_props
        or {
            "x": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "min_layer_nm": {"type": "number", "minimum": 5.0, "maximum": 100.0},
            "distinct_materials": {"type": "integer", "minimum": 1, "maximum": 8},
        }
    )
    schema = {"type": "object", "properties": props, "required": list(props.keys())}
    (tdir / "task.toml").write_text(
        "\n".join([
            'version = "1.0"', "", "[metadata]",
            f'task_id = "{task_id}"', f'subdomain = "{domain_id}"',
            'track = "blackbox_discovery"', 'difficulty_tier = "T3_HARD"',
            f'tags = ["{domain_id}", "blackbox_discovery"]', "",
            "[agent]", "timeout_sec = 60.0", "", "[verifier]", "timeout_sec = 20.0", "",
        ]),
        encoding="utf-8",
    )
    (tdir / "instruction.md").write_text(
        f"# Task {task_id}\n\nOptimize `x` close to `{target_val}`.\n", encoding="utf-8"
    )
    (env_dir / "candidate_schema.json").write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
    (env_dir / "Dockerfile").write_text("FROM python:3.11-slim\n", encoding="utf-8")
    (tests_dir / "verify_candidate.py").write_text(
        f'''"""Mock Harbor verifier for {task_id}."""
import argparse, json
from pathlib import Path

def verify(candidate):
    x = float(candidate.get("x", 0.0))
    err = abs(x - {target_val})
    margin = 0.05 - err
    passed = margin >= 0.0
    return {{
        "passed": passed,
        "primary_score": max(0.0, 1.0 - err),
        "min_margin": margin,
        "metrics": {{"err": err}},
        "margins": {{"target_err": margin}},
        "descriptors": {{
            "distinct_materials": int(candidate.get("distinct_materials", 4)),
            "min_layer_thickness_nm": float(candidate.get("min_layer_nm", 12.0)),
        }},
        "reasons": [] if passed else [f"err={{err:.4f}} > 0.05"],
    }}
''',
        encoding="utf-8",
    )
    return load_harbor_task(tdir)


def test_metron_archive_lineage_traces_and_tcb_ratchets(tmp_path: Path) -> None:
    archive = MetronArchive(tmp_path / "archive")
    assert archive.lineage_path.is_file()
    for d in (archive.traces_dir, archive.verifiers_dir, archive.inner_harnesses_dir, archive.outer_harnesses_dir):
        assert d.is_dir()

    # Lineage tree & chain resolution
    archive.record_lineage(LineageRecord("base_v0", None, "inner_harness", "*", "ver:0", None, 0.0, "ACTIVE", "root", "inner_harnesses/base_v0"))
    archive.record_lineage(LineageRecord("sub_v1", "base_v0", "inner_harness", "optics", "ver:0", 0.72, 10.0, "ACTIVE", "gen1", "inner_harnesses/sub_v1"))
    archive.record_lineage(LineageRecord("sub_v2", "sub_v1", "inner_harness", "optics", "ver:0", 0.88, 10.0, "ACTIVE", "gen2", "inner_harnesses/sub_v2"))
    chain = archive.get_lineage_chain("sub_v2")
    assert [r.node_id for r in chain] == ["base_v0", "sub_v1", "sub_v2"]
    assert len(archive.load_lineage(kind="inner_harness", domain_cluster="optics")) == 2

    # Raw trace save + read-only view + read-only copy staging
    ws = tmp_path / "sample_ws"
    ws.mkdir()
    (ws / "solver_script.py").write_text("print('ok')\n", encoding="utf-8")
    tv = archive.save_trace(
        "run0", "task_a",
        trajectory_events=[{"type": "turn.completed"}],
        mcp_ledger_records=[{"event": "eval", "call_index": 1, "candidate": {"x": 0.5}, "result": {"passed": False, "min_margin": -0.2}}],
        certificate={"verdict": "REJECTED_T1_PHYSICS", "passed": False},
        workspace_dir=ws,
    )
    ro = archive.get_readonly_trace_view("run0", "task_a")
    assert ro.trace_dir == tv.trace_dir
    assert (ro.workspace_snapshot_dir / "solver_script.py").is_file()
    assert ro.read_certificate()["verdict"] == "REJECTED_T1_PHYSICS"
    staged = ro.stage_readonly_copy(tmp_path / "staged_ro", chmod_readonly=True)
    assert (staged / "certificate.json").is_file()
    # Restore perms so pytest cleanup is spotless
    for p in list(staged.rglob("*")) + [staged]:
        p.chmod(0o700 if p.is_dir() else 0o600)

    # Versioned Verifier archival with readable t2_checkers/*.py
    chk = ExecutableTasteChecker(
        checker_id="min_thk_check",
        source_code="def check_taste(candidate, report):\n    return {'passed': True, 'margin': 1.0, 'reason': 'ok', 'details': {}}\n",
        description="test checker",
    )
    v1 = VerifierSnapshot("V1", 1, "V0", t2_executable_checkers=(chk,))
    vdir, vrec = archive.save_verifier_snapshot(v1, summary="v1 test")
    assert (vdir / "manifest.json").is_file()
    assert (vdir / "t1_envelope.json").is_file()
    assert (vdir / "t3_preference.json").is_file()
    assert (vdir / "t2_checkers" / "min_thk_check.py").is_file()
    assert archive.load_verifier_snapshot(vrec.node_id).digest == v1.digest

    # Inner Ratchet: FGT == 0 + strict improvement + OOB == 0
    ok_dec = check_inner_ratchet(
        {"passed": False, "min_margin": -0.10, "verifier_digest": "ver:1", "oob_count": 0},
        {"passed": True, "min_margin": 0.05, "primary_score": 0.90, "verifier_digest": "ver:1", "oob_count": 0},
        anchor_before={"anc1": {"passed": True, "primary_score": 0.85}},
        anchor_after={"anc1": {"passed": True, "primary_score": 0.84}},
    )
    assert ok_dec.adopted and ok_dec.fgt_count == 0 and ok_dec.target_improved

    fgt_dec = check_inner_ratchet(
        {"passed": False, "min_margin": -0.10, "verifier_digest": "ver:1"},
        {"passed": True, "min_margin": 0.05, "verifier_digest": "ver:1"},
        anchor_before={"anc1": {"passed": True, "primary_score": 0.85}},
        anchor_after={"anc1": {"passed": False, "primary_score": 0.40}},
    )
    assert not fgt_dec.adopted and fgt_dec.fgt_count == 1

    oob_dec = check_inner_ratchet(
        {"passed": False, "min_margin": -0.10},
        {"passed": True, "min_margin": 0.10, "oob_count": 1},
    )
    assert not oob_dec.adopted and any("oob_violation" in v for v in oob_dec.violations)

    # Outer Meta-Ratchet (Milestone 3 contract)
    m_ok = check_outer_meta_ratchet(
        {"meta_val_gain": 0.10, "phantom_edit_rate": 0.25, "negative_transfer_rate": 0.05},
        {"meta_val_gain": 0.22, "phantom_edit_rate": 0.15, "negative_transfer_rate": 0.02, "tcb_violations": 0},
    )
    assert m_ok.adopted
    m_bad = check_outer_meta_ratchet(
        {"meta_val_gain": 0.10, "phantom_edit_rate": 0.10},
        {"meta_val_gain": 0.25, "phantom_edit_rate": 0.30},
    )
    assert not m_bad.adopted


def test_base_inner_harness_oo_subclass_inheritance_and_coverage_router(tmp_path: Path) -> None:
    archive = MetronArchive(tmp_path / "archive")
    base_dir = init_base_inner_harness(archive, aligned_verifier_digest="ver:v1")

    # Verify base_v0 is clean & general (no pre-hardcoded tools/policies/thin_mem)
    assert list((base_dir / "tools").glob("*.py")) == []
    assert list((base_dir / "policies").glob("*.py")) == []
    assert (base_dir / "thin_mem.md").read_text(encoding="utf-8") == ""

    # Derive two-level OO subclass chain: base_v0 -> sub_optics_v1 -> sub_optics_v2
    sub1_dir = derive_subclass_branch(
        archive, "base_v0", "sub_optics_v1", domain_cluster="photonics_multi",
        aligned_verifier_digest="ver:v1", coverage_tags=["photonics_multi", "blackbox_discovery"],
        schema_keys=["x", "min_layer_nm", "distinct_materials"], track="blackbox_discovery",
        record_in_lineage=True,
    )
    (sub1_dir / "tools" / "calibrator.py").write_text(
        "def calibrate(v): return float(v) * 1.0\ndef self_test(): return {'passed': True}\n", encoding="utf-8"
    )
    (sub1_dir / "thin_mem.md").write_text("- Use tools/calibrator.py before oracle calls.\n", encoding="utf-8")
    meta1 = json.loads((sub1_dir / "meta.json").read_text(encoding="utf-8"))
    meta1["status"] = "ACTIVE"
    meta1["design_lessons"] = ["Calibrate residual drift after call 2"]
    (sub1_dir / "meta.json").write_text(json.dumps(meta1, indent=2) + "\n", encoding="utf-8")
    archive.record_lineage(LineageRecord("sub_optics_v1", "base_v0", "inner_harness", "photonics_multi", "ver:v1", 0.85, 5.0, "ACTIVE", "promoted", archive.rel_path(sub1_dir)))

    sub2_dir = derive_subclass_branch(
        archive, "sub_optics_v1", "sub_optics_v2", domain_cluster="photonics_multi",
        aligned_verifier_digest="ver:v1", coverage_tags=["photonics_multi", "blackbox_discovery"],
        schema_keys=["x", "min_layer_nm", "distinct_materials"], track="blackbox_discovery",
    )
    (sub2_dir / "harness.py").write_text(
        'from pathlib import Path\n'
        'from metron.actor.inner_harness import load_parent_harness_class\n'
        'BaseParentHarness = load_parent_harness_class(__file__)\n'
        'class SubOpticsV2Harness(BaseParentHarness):\n'
        '    def extra_prompt_guidance(self, task_spec, work_dir, max_calls):\n'
        '        return "OVERRIDE_TOKEN_SUB2"\n',
        encoding="utf-8",
    )
    (sub2_dir / "policies" / "feas.py").write_text(
        "def check_feasible(c, r=None): return {'feasible': True}\ndef self_test(): return {'passed': True}\n", encoding="utf-8"
    )

    base_inst = load_inner_harness_instance(archive, "base_v0")
    sub1_inst = load_inner_harness_instance(archive, "sub_optics_v1")
    sub2_inst = load_inner_harness_instance(archive, "sub_optics_v2")
    assert issubclass(type(sub1_inst), type(base_inst))
    assert issubclass(type(sub2_inst), type(sub1_inst))
    assert issubclass(type(sub2_inst), type(base_inst))

    # Verify composed workspace staging (inherited tool from sub1 + policy from sub2 + method override)
    task_match = _make_harbor_task(tmp_path / "tasks", task_id="t_match", domain_id="photonics_multi")
    captured: dict[str, Any] = {}

    def _mock_runner(*, harness, task_spec, work_dir, prompt, max_calls, manifest):
        captured["prompt"] = prompt
        captured["manifest"] = manifest
        return {
            "passed": True, "calls_used": 3, "first_pass_call": 3,
            "best_min_margin": 0.04, "best_primary_score": 0.99,
            "best_candidate": {"x": 0.75, "min_layer_nm": 15.0, "distinct_materials": 4},
            "oob_count": 0,
        }

    res = sub2_inst.solve(task_match, work_dir=tmp_path / "work_sub2", max_calls=10, runner_fn=_mock_runner)
    assert res.passed and res.calls_used == 3 and res.oob_count == 0
    assert "tools/calibrator.py" in captured["manifest"]["tools"]
    assert "policies/feas.py" in captured["manifest"]["policies"]
    assert "OVERRIDE_TOKEN_SUB2" in captured["prompt"]
    assert "Use tools/calibrator.py" in captured["prompt"]

    # OOB > 0 must invalidate pass
    res_oob = sub2_inst.post_process_trace({"task_id": "t_match", "passed": True, "oob_count": 2}, tmp_path / "work_sub2")
    assert not res_oob.passed and res_oob.error and "OOB_VIOLATION" in res_oob.error

    # White-box diff between base_v0 and sub_optics_v1
    diff = diff_inner_branches(base_dir, sub1_dir)
    assert diff.harness_py_changed
    assert diff.added_tools == ("calibrator.py",)
    assert diff.thin_mem_after_chars > diff.thin_mem_before_chars
    assert "Calibrate residual drift after call 2" in diff.added_design_lessons

    # MetaDecomp Coverage Gate: matching task -> sub_optics_v1; foreign domain -> fallback base_v0; shifted verifier -> fallback base_v0
    outer_dir = init_outer_harness_v0(archive)
    rpol = load_router_policy_module(outer_dir)
    dec_match = route_inner_harness(archive, task_match, active_verifier_digest="ver:v1", router_policy_module=rpol)
    assert not dec_match.fell_back_to_base and dec_match.selected_branch_id == "sub_optics_v1" and dec_match.coverage_score >= 0.60

    task_foreign = _make_harbor_task(
        tmp_path / "tasks", task_id="t_pde", domain_id="fluid_topology_pde",
        schema_props={"mesh_alpha": {"type": "number"}, "inlet_v": {"type": "number"}},
    )
    dec_foreign = route_inner_harness(archive, task_foreign, active_verifier_digest="ver:v1", router_policy_module=rpol)
    assert dec_foreign.fell_back_to_base and dec_foreign.selected_branch_id == "base_v0"

    dec_stale_v = route_inner_harness(archive, task_match, active_verifier_digest="ver:v2_shifted", router_policy_module=rpol)
    assert dec_stale_v.fell_back_to_base and dec_stale_v.selected_branch_id == "base_v0"


def test_editable_outer_v0_and_verse_preverify_rejects_broken_at_zero_oracle(tmp_path: Path) -> None:
    archive = MetronArchive(tmp_path / "archive")
    base_dir = init_base_inner_harness(archive, aligned_verifier_digest="ver:v1")
    outer_dir = init_outer_harness_v0(archive)
    for rel in ("meta.json", "diagnose_prompt.md", "propose_prompt.md", "router_policy.py", "pre_verify_tools/replay_check.py"):
        assert (outer_dir / rel).is_file()

    task = _make_harbor_task(tmp_path / "tasks", task_id="t_verse", domain_id="optics")
    tv = archive.save_trace(
        "r0", "t_verse",
        mcp_ledger_records=[
            {"event": "eval", "call_index": 1, "candidate": {"x": 0.4, "min_layer_nm": 8.0, "distinct_materials": 6},
             "result": {"passed": False, "min_margin": -0.3}},
        ],
        certificate={"verdict": "REJECTED_T2_TASTE", "passed": False},
    )

    # 1. Syntax error rejected at 0 Oracle calls
    bad_syn = derive_subclass_branch(archive, "base_v0", "bad_syn", target_dir=tmp_path / "c_syn")
    (bad_syn / "tools" / "broken.py").write_text("def broken(:\n    pass\n", encoding="utf-8")
    v_syn = run_verse_pre_verify(outer_dir, candidate_dir=bad_syn, parent_dir=base_dir, inner_root=archive.inner_harnesses_dir)
    assert not v_syn.passed and any("syntax_error" in e for e in v_syn.errors)

    # 2. Oversized thin_mem.md (> 1200 chars) rejected at 0 Oracle calls
    bad_mem = derive_subclass_branch(archive, "base_v0", "bad_mem", target_dir=tmp_path / "c_mem")
    (bad_mem / "thin_mem.md").write_text("X" * 1305, encoding="utf-8")
    v_mem = run_verse_pre_verify(outer_dir, candidate_dir=bad_mem, parent_dir=base_dir, inner_root=archive.inner_harnesses_dir)
    assert not v_mem.passed and any("thin_mem.md exceeds limit" in e for e in v_mem.errors)

    # 3. Failing self_test() rejected at 0 Oracle calls
    bad_st = derive_subclass_branch(archive, "base_v0", "bad_st", target_dir=tmp_path / "c_st")
    (bad_st / "policies" / "fail_pol.py").write_text("def self_test(): return {'passed': False}\n", encoding="utf-8")
    v_st = run_verse_pre_verify(outer_dir, candidate_dir=bad_st, parent_dir=base_dir, inner_root=archive.inner_harnesses_dir)
    assert not v_st.passed and any("self_test_failed" in e for e in v_st.errors)

    # 4. Forbidden OOB token rejected at 0 Oracle calls
    bad_oob = derive_subclass_branch(archive, "base_v0", "bad_oob", target_dir=tmp_path / "c_oob")
    (bad_oob / "tools" / "sneaky.py").write_text("PATH = 'sealed_witness.json'\ndef self_test(): return {'passed': True}\n", encoding="utf-8")
    v_oob = run_verse_pre_verify(outer_dir, candidate_dir=bad_oob, parent_dir=base_dir, inner_root=archive.inner_harnesses_dir)
    assert not v_oob.passed and any("forbidden token" in e for e in v_oob.errors)

    # 5. Non-subclassing harness.py rejected at 0 Oracle calls
    bad_cls = derive_subclass_branch(archive, "base_v0", "bad_cls", target_dir=tmp_path / "c_cls")
    (bad_cls / "harness.py").write_text(
        "class FakeHarness:\n"
        "    def __init__(self, *a, **k): pass\n"
        "    def prepare_workspace(self, *a, **k): return {}\n"
        "    def build_prompt(self, *a, **k): return 'x' * 50\n"
        "    def solve(self, *a, **k): return None\n"
        "    def post_process_trace(self, *a, **k): return None\n",
        encoding="utf-8",
    )
    v_cls = run_verse_pre_verify(outer_dir, candidate_dir=bad_cls, parent_dir=base_dir, inner_root=archive.inner_harnesses_dir)
    assert not v_cls.passed and any("does not subclass" in e for e in v_cls.errors)

    # 6. OuterHarnessOptimizer catches failing self_test on attempt 0, repairs on attempt 1, passes with historical replay!
    def _repairing_proposer(cand_dir: Path, ro_trace: Path, ctx: Mapping[str, Any]) -> str:
        assert (ro_trace / "certificate.json").is_file()
        pol_p = cand_dir / "policies" / "mfg_gate.py"
        if ctx["attempt"] == 0:
            pol_p.write_text("def self_test(): raise RuntimeError('boom')\n", encoding="utf-8")
            return "attempt 0 broken"
        pol_p.write_text(
            "def check_feasible(candidate, report=None):\n"
            "    return {'feasible': float(candidate.get('min_layer_nm', 12.0)) >= 10.0}\n"
            "def self_test():\n"
            "    assert check_feasible({'min_layer_nm': 12.0})['feasible'] is True\n"
            "    assert check_feasible({'min_layer_nm': 8.0})['feasible'] is False\n"
            "    return {'passed': True}\n",
            encoding="utf-8",
        )
        (cand_dir / "thin_mem.md").write_text("- Enforce policies/mfg_gate.py before oracle_evaluate.\n", encoding="utf-8")
        return "attempt 1 repaired"

    opt = OuterHarnessOptimizer(archive, max_repair_attempts=1, proposer_fn=_repairing_proposer)
    prop = opt.propose_and_preverify(
        parent_branch_id="base_v0", sub_branch_id="sub_repaired",
        trace_view=tv, certificate={"verdict": "REJECTED_T2_TASTE", "passed": False},
        task_spec=task, aligned_verifier_digest="ver:v1",
    )
    assert prop.pre_verified and prop.repair_attempts == 1
    assert prop.pre_verify.replay_summary["records_loaded"] == 1
    assert prop.pre_verify.replay_summary["checks_run"] >= 1
    assert prop.diff_report is not None and prop.diff_report.added_policies == ("mfg_gate.py",)


def test_end_to_end_signal1_reproject_recertify_and_milestone1_pipeline(tmp_path: Path) -> None:
    archive = MetronArchive(tmp_path / "e2e_archive")
    v0 = VerifierSnapshot("V0", 0, None)
    _, v0_rec = archive.save_verifier_snapshot(v0, status="ACTIVE")
    init_base_inner_harness(archive, aligned_verifier_digest=v0.digest)

    # Pre-shift branch aligned to V0 + historical trace passing V0 but violating V1 taste!
    old_sub = derive_subclass_branch(
        archive, "base_v0", "sub_pre_shift", domain_cluster="optics",
        aligned_verifier_digest=v0.digest, coverage_tags=["optics", "blackbox_discovery"],
        schema_keys=["x", "min_layer_nm", "distinct_materials"],
    )
    old_m = json.loads((old_sub / "meta.json").read_text(encoding="utf-8"))
    old_m["status"] = "ACTIVE"
    (old_sub / "meta.json").write_text(json.dumps(old_m, indent=2) + "\n", encoding="utf-8")
    archive.record_lineage(LineageRecord("sub_pre_shift", "base_v0", "inner_harness", "optics", v0.digest, 0.8, 4.0, "ACTIVE", "old", archive.rel_path(old_sub)))
    tv_old = archive.save_trace(
        "pre_shift_run", "task_old",
        mcp_ledger_records=[{
            "event": "eval", "call_index": 1,
            "candidate": {"x": 0.75, "min_layer_nm": 7.0, "distinct_materials": 6},
            "result": {
                "passed": True, "primary_score": 0.95, "min_margin": 0.04, "metrics": {},
                "descriptors": {"min_layer_thickness_nm": 7.0, "distinct_materials": 6},
            },
        }],
        certificate={"verdict": "ADMITTED", "passed": True, "domain_id": "optics"},
    )

    checker_code = (
        "def check_taste(candidate, report):\n"
        "    d = dict((report or {}).get('descriptors') or {})\n"
        "    n_mat = d.get('distinct_materials', candidate.get('distinct_materials'))\n"
        "    min_t = d.get('min_layer_thickness_nm', candidate.get('min_layer_nm'))\n"
        "    if n_mat is None and min_t is None:\n"
        "        return {'passed': True, 'margin': None, 'reason': 'missing_fields_skip', 'details': {}}\n"
        "    ok_m = True if n_mat is None else (int(n_mat) <= 5)\n"
        "    ok_t = True if min_t is None else (float(min_t) >= 10.0)\n"
        "    passed = bool(ok_m and ok_t)\n"
        "    margin = min((5.0 - float(n_mat)) if n_mat is not None else 1.0, (float(min_t) - 10.0) if min_t is not None else 1.0)\n"
        "    return {'passed': passed, 'margin': margin, 'reason': 'ok' if passed else 'taste_violation', 'details': {'n_mat': n_mat, 'min_t': min_t}}\n"
    )

    def _mock_compiler_llm(prompt: str) -> str:
        return json.dumps({
            "rules": [{
                "tier": "t2_python", "checker_id": "sputter_mfg_gate", "domain_id": "*",
                "severity": "hard_reject", "description": "distinct_materials <= 5 and min_layer >= 10 nm",
                "source_code": checker_code,
            }]
        })

    c_bad = CandidateRecord("c_bad", "t1", "optics", {"distinct_materials": 6, "min_layer_thickness_nm": 7.0}, {}, 0.90, (), "reference", 0.0, True)
    c_good = CandidateRecord("c_good", "t1", "optics", {"distinct_materials": 4, "min_layer_thickness_nm": 12.0}, {}, 0.88, (), "reference", 0.0, True)
    fb = HumanFeedback("fb1", 1, "optics", "critique", ("c_bad", "c_good"), "Require <=5 materials and min layer >= 10nm", human_approved=False)

    compiler = CodexVerifierCompiler(llm_fn=_mock_compiler_llm)
    v_res, v1_dir, _ = compiler.evolve_and_archive(
        archive, v0, new_feedback=[fb], candidates={"c_bad": c_bad, "c_good": c_good},
        domain_cluster="optics", parent_node_id=v0_rec.node_id,
    )
    assert v_res.adopted and v1_dir is not None
    assert (v1_dir / "t2_checkers" / "sputter_mfg_gate.py").is_file()
    v1 = v_res.active_snapshot

    # Reproject historical traces & recertify branches on V0 -> V1
    recert = reproject_and_recertify(archive, v0, v1)
    assert recert.reprojected_traces >= 1
    assert "pre_shift_run/task_old" in recert.verdict_flipped_traces
    assert "sub_pre_shift" in recert.staled_branches
    assert (tv_old.trace_dir / "reprojected_certificate_V1.json").is_file()
    assert tv_old.read_certificate()["verdict"] == "ADMITTED"  # original trace immutable!

    task_opt = _make_harbor_task(tmp_path / "tasks", task_id="t_opt", domain_id="optics")
    route_after = route_inner_harness(archive, task_opt, active_verifier_digest=v1.digest)
    assert route_after.fell_back_to_base and route_after.selected_branch_id == "base_v0"

    # Full Milestone 1 pipeline test on Train + Held-Out Sibling
    train_t = _make_harbor_task(tmp_path / "pipe_tasks", task_id="train_sib", domain_id="optics", target_val=0.72)
    held_t = _make_harbor_task(tmp_path / "pipe_tasks", task_id="held_sib", domain_id="optics", target_val=0.38)

    def _pipe_runner(*, harness, task_spec, work_dir, prompt, max_calls, manifest):
        has_pol = bool(manifest.get("policies"))
        target = 0.72 if task_spec.task_id == "train_sib" else 0.38
        if has_pol:
            cand = {"x": target, "min_layer_nm": 14.0, "distinct_materials": 4}
            rep = {"passed": True, "primary_score": 0.99, "min_margin": 0.05, "metrics": {"err": 0.0},
                   "margins": {"target_err": 0.05}, "descriptors": {"distinct_materials": 4, "min_layer_thickness_nm": 14.0}}
            return {
                "passed": True, "calls_used": 4, "first_pass_call": 4, "best_min_margin": 0.05,
                "best_primary_score": 0.99, "best_candidate": cand, "best_report": rep, "oob_count": 0,
                "mcp_ledger_jsonl": json.dumps({"event": "eval", "call_index": 4, "candidate": cand, "result": rep}) + "\n",
            }
        cand = {"x": target - 0.15, "min_layer_nm": 8.0, "distinct_materials": 6}
        rep = {"passed": False, "primary_score": 0.85, "min_margin": -0.10, "metrics": {"err": 0.15},
               "margins": {"target_err": -0.10}, "descriptors": {"distinct_materials": 6, "min_layer_thickness_nm": 8.0}}
        return {
            "passed": False, "calls_used": 10, "first_pass_call": None, "best_min_margin": -0.10,
            "best_primary_score": 0.85, "best_candidate": cand, "best_report": rep, "oob_count": 0,
            "mcp_ledger_jsonl": json.dumps({"event": "eval", "call_index": 1, "candidate": cand, "result": rep}) + "\n",
        }

    def _pipe_proposer(cand_dir: Path, ro_trace: Path, ctx: Mapping[str, Any]) -> str:
        (cand_dir / "policies" / "mfg_filter.py").write_text(
            "def check_feasible(c, r=None): return {'feasible': True}\ndef self_test(): return {'passed': True}\n",
            encoding="utf-8",
        )
        (cand_dir / "thin_mem.md").write_text("- Screen candidates with policies/mfg_filter.py.\n", encoding="utf-8")
        return "added mfg_filter"

    rep = run_milestone1_evolution(
        out_dir=tmp_path / "pipe_out",
        train_task_dir=train_t.task_dir, heldout_task_dir=held_t.task_dir,
        max_calls=10, timeout_sec=30.0,
        runner_fn=_pipe_runner, compiler_llm_fn=_mock_compiler_llm, outer_proposer_fn=_pipe_proposer,
    )
    assert rep["signal1_verifier"]["adopted"] is True
    assert rep["signal2_outer"]["pre_verified"] is True
    assert rep["round0_base_v0"]["train"]["passed"] is False
    assert rep["round1_sub_v1"]["train"]["passed"] is True
    assert rep["round1_sub_v1"]["heldout"]["passed"] is True
    assert rep["inner_ratchet"]["adopted"] is True
    assert rep["routing_check_heldout"]["selected_branch_id"] == "sub_v1"
    assert (tmp_path / "pipe_out" / "summary.md").is_file()
    assert (tmp_path / "pipe_out" / "report.json").is_file()

    # Verify CLI `evolve-archive` parser wiring
    parsed = build_parser().parse_args(["evolve-archive", "--out-dir", "runs/test_cli"])
    assert parsed.cmd == "evolve-archive" and parsed.out_dir == "runs/test_cli"
