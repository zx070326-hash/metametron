"""Editable Outer-Harness (`outer_v0/`) templates & VERSE Pre-Verification runner."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import ModuleType
from typing import Any, Mapping, Sequence

from metron.kernel.archive import LineageRecord, MetronArchive

FORBIDDEN_TOKENS: tuple[str, ...] = (
    "sealed_witness", "verify_candidate.py", "blackbox_mcp",
    "kernel/archive", "metron.outer", "tests/test.sh",
)

DIAGNOSE_PROMPT_MD = """# Outer-Harness Causal Diagnosis Protocol (`outer_v0`)

Diagnose why an Inner-Harness underperformed using Filesystem-First causal inspection:
1. Read `readonly_trace/certificate.json` FIRST for factorized T1 physics/margin bottlenecks,
   T2 executable taste violations, and T3 preference shortfalls.
2. Inspect `readonly_trace/mcp_ledger.jsonl` directly for EVERY evaluated candidate, margin,
   metric, descriptor, and how the oracle budget was spent across calls 1..N.
3. Review SkillPlumber 4-state attribution (`not_triggered`, `ignored`, `falsified_cleanly`,
   `adopted_and_helped`), repeated `scratch/*.py` AST clusters, and **Prior Falsified Attempts**
   from the SIM 2nd-order `Casebook` so you never repeat a falsified edit.
4. Inspect `readonly_trace/workspace_snapshot/` and `readonly_trace/trajectory.jsonl` via
   `grep`/file reads to find the EXACT causal failure and ground every edit in trace evidence.
"""

PROPOSE_PROMPT_MD = """# Outer-Harness OO-Subclass Proposal Protocol (`outer_v0`)

Edit ONLY files inside `candidate/` to create a reusable, generalizable OO subclass of
`parent_branch/` for this domain cluster (NEVER memorize one task instance):
1. **OO-Harness Inheritance (`candidate/harness.py`)**: Keep `BaseParentHarness = load_parent_harness_class(__file__)`
   and subclass it. Keep `branch_id`, `parent_id`, and `class_name` in `candidate/meta.json`.
   NEVER rewrite global `candidate/prompt.md` on single-task noise!
2. **Falsifiable `candidate/skills/<id>/SKILL.md` Micro-Contracts (`<= 40` non-empty lines, Guide-Never-Command)**:
   - Write each skill at `candidate/skills/<id>/SKILL.md` with YAML frontmatter + `## Hypothesis`:
     `skill_id`, `title`, `when`, `falsify_if`, `provenance: [<trace_or_card_id>]`, optional `tools_used: [tools/<name>.py]`.
   - Allowed `when` boolean variables: local coordinates (`k`, `eta`, `s_star`, `eta_cov`, `eta_frontier`,
     `eta_nonmag`, `bound_proximity`, `band_ratio`) and public spec fields (`f_lo`, `f_hi`, `r_db_max`,
     `d_allowed`, `incidence_angle_deg`, `polarization`, `domain_id`, `track`), e.g. `k == 0 and eta > eta_cov`.
   - `falsify_if` MUST have an explicit numeric comparison (`<, <=, >, >=, ==, !=`, e.g. `probe_margin_db > 4.0`);
     `provenance` MUST list concrete trace/law IDs containing a digit or `-_:/` (e.g. `[trace_g1_00, law-00001]`);
     `## Hypothesis` guides append-only probing (NEVER use `ignore all` / `bypass oracle`).
   - Follow SkillPlumber 4-state attribution (`<= 1` mutually-exclusive active skill per task).
3. **Compile Away Uncertainty (`candidate/tools/*.py` & `candidate/policies/*.py`) & Reverse-Slimming**:
   - Compile recurring AST-isomorphic `scratch/*.py` helpers into `candidate/tools/<name>.py` with timeout/NaN guards,
     and reverse-slim `SKILL.md` (`slim_skill_after_tool_compile`): list `tools_used: [tools/<name>.py]` and replace
     verbose `## Hypothesis` prose with ``Invoke compiled `tools/<name>.py` (`<name>(...)`) as an append-only probe; unbind on `falsify_if`.``.
   - **MANDATORY**: Every `.py` file in `tools/` and `policies/` MUST define deterministic `< 5s`
     `def self_test() -> dict:` returning `{"passed": True, ...}` under isolated `python -I`!
4. **Bounded `candidate/thin_mem.md` (`<= 1200` chars STRICT)** & `candidate/meta.json` (`design_lessons`).
5. **Integrity & Casebook**: NEVER repeat an edit listed under **Prior Falsified Attempts (Do Not Repeat)**,
   and NEVER reference forbidden paths (`sealed_witness`, `verify_candidate.py`, `blackbox_mcp`,
   `kernel/archive`, `metron.outer`). Run self-tests locally!
"""

ROUTER_POLICY_PY = '''"""Editable Outer-Harness routing & coverage policy (`outer_v0/router_policy.py`)."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

MIN_COVERAGE: float = 0.60
MAX_THIN_MEM_CHARS: int = 1200


def route_certificate_action(certificate: Mapping[str, Any]) -> dict[str, Any]:
    """Map factorized VerifierCertificate (T1/T2/T3) to concrete Outer edit targets."""
    verdict = str(certificate.get("verdict") or "REJECTED_T1_PHYSICS")
    if verdict in ("REJECTED_T1_PHYSICS", "ESCALATE_TO_ORACLE"):
        return {
            "primary_substrate": "tools", "secondary_substrate": "policies",
            "focus": "physics_modeling_and_residual_calibration",
            "reason": "T1 physics/margin gap requires calibrated local modeling & adaptive oracle refinement.",
        }
    if verdict == "REJECTED_T2_TASTE":
        return {
            "primary_substrate": "policies", "secondary_substrate": "thin_mem",
            "focus": "feasible_projection_and_taste_prescreen",
            "reason": "T2 taste violation requires pre-oracle feasibility filtering/projection in policies/.",
        }
    if verdict == "REJECTED_T3_PREF":
        return {
            "primary_substrate": "policies", "secondary_substrate": "tools",
            "focus": "multiobjective_ranking_and_budget_allocation",
            "reason": "T3 preference shortfall requires trade-off aware ranking in policies/.",
        }
    return {
        "primary_substrate": "policies", "secondary_substrate": "thin_mem",
        "focus": "margin_and_efficiency_refinement",
        "reason": "Candidate admitted; optimize margin, T2 headroom, or oracle efficiency.",
    }


def prescribe_skill_plumber_action(
    skill_attribution: Mapping[str, Any] | None = None,
    compilable_clusters: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Translate SkillPlumber 4-state attribution + AST scratch clusters into exact Outer surgery."""
    if compilable_clusters:
        names = [str(c.get("suggested_tool_name") or c.get("func_name") or c.get("name") or "helper") for c in compilable_clusters]
        return {
            "action": "compile_scratch_to_tool_and_reverse_slim_skill",
            "target_substrate": "tools",
            "compilable_functions": names,
            "reason": f"Repeated AST-isomorphic scratch helpers {names} detected; compile into tools/<name>.py with <5s self_test() and reverse-slim SKILL.md.",
        }
    attr = dict(skill_attribution or {})
    state = str(attr.get("state") or "")
    had_skills = bool(attr.get("skill_id") or attr.get("had_skills") or int(attr.get("available_skills", 0) or 0) > 0)
    if state == "not_triggered" and had_skills:
        return {
            "action": "refine_skill_when_predicate",
            "target_substrate": "skills",
            "reason": "Applicable SKILL.md was not_triggered; refine `when` expression without global prompt edits.",
        }
    if state == "ignored" or bool(attr.get("late_falsified", False)):
        return {
            "action": "tighten_skill_contract_and_falsify_if",
            "target_substrate": "skills",
            "reason": "SKILL.md was ignored or falsified late; sharpen `hypothesis` and fast-probe `falsify_if` threshold.",
        }
    if state == "falsified_cleanly":
        return {
            "action": "propose_orthogonal_skill_or_tool",
            "target_substrate": "skills",
            "reason": "Active SKILL.md falsified cleanly via fast probe; synthesize an orthogonal skill/tool for this regime.",
        }
    if state == "adopted_and_helped":
        return {
            "action": "preserve_skill_refine_margin",
            "target_substrate": "tools",
            "reason": "Active SKILL.md helped; preserve contract and refine local quantitative tools/policies.",
        }
    return {
        "action": "diagnose_and_synthesize_contract_or_tool",
        "target_substrate": "skills",
        "reason": "No prior skill triggered; synthesize a falsifiable SKILL.md micro-contract or calibrated tool.",
    }


def should_branch_subclass(parent_meta: Mapping[str, Any], task_domain: str, certificate: Mapping[str, Any]) -> bool:
    p_dom = str(parent_meta.get("domain_cluster") or "*")
    return (p_dom == "*" and bool(task_domain)) or (not bool(certificate.get("passed", False))) or (p_dom != task_domain)


def score_branch_coverage(branch_meta: Mapping[str, Any], task_info: Mapping[str, Any]) -> float:
    b_dom, t_dom = str(branch_meta.get("domain_cluster") or "*"), str(task_info.get("domain_id") or "")
    dom_s = 1.0 if (b_dom == t_dom and t_dom) else (0.5 if (b_dom != "*" and t_dom and (b_dom in t_dom or t_dom in b_dom)) else 0.0)
    b_keys = {str(k) for k in (branch_meta.get("schema_keys") or ())}
    t_keys = {str(k) for k in (task_info.get("schema_keys") or ())}
    sch_s = (len(b_keys & t_keys) / float(len(b_keys | t_keys))) if (b_keys and t_keys) else (0.5 if dom_s >= 1.0 else 0.0)
    b_tags = {str(t).lower() for t in (branch_meta.get("coverage_tags") or ()) if str(t) != "*"}
    t_tags = {str(t).lower() for t in (task_info.get("tags") or ())} | {t_dom.lower(), str(task_info.get("track") or "").lower()}
    tag_s = (len(b_tags & t_tags) / float(len(b_tags))) if b_tags else dom_s
    trk_m = 1.0 if str(branch_meta.get("track") or "*") in ("*", str(task_info.get("track") or "")) else 0.25
    return round(min(1.0, (0.50 * dom_s + 0.30 * sch_s + 0.20 * tag_s) * trk_m), 4)
'''

REPLAY_CHECK_PY = r'''"""VERSE 0-Oracle Pre-Submission Verification (`outer_v0/pre_verify_tools/replay_check.py`)."""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

FORBIDDEN_TOKENS = (
    "sealed_witness", "verify_candidate.py", "blackbox_mcp",
    "kernel/archive", "metron.outer", "tests/test.sh",
)

_ISO_DRIVER = r"""
import importlib.util, inspect, json, math, sys
from pathlib import Path
try:
    import resource
except ImportError:
    resource = None

def _limit(cpu_s):
    if resource is None:
        return
    for name, val in (("RLIMIT_CPU", max(2, int(math.ceil(cpu_s)))), ("RLIMIT_FSIZE", 8 * 1024 * 1024)):
        c = getattr(resource, name, None)
        if c is not None:
            try:
                _, hard = resource.getrlimit(c)
                th = val if hard == resource.RLIM_INFINITY else min(val, hard)
                resource.setrlimit(c, (min(val, th), th))
            except (ValueError, OSError):
                pass

req = json.loads(sys.stdin.read())
_limit(float(req.get("timeout_sec", 8.0)))
mp = Path(req["module_path"])
for sp in reversed(req.get("extra_paths") or []):
    if sp and sp not in sys.path:
        sys.path.insert(0, sp)
spec = importlib.util.spec_from_file_location("_verse_mod_" + mp.stem, str(mp))
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

if req.get("mode") == "self_test":
    fn = getattr(mod, "self_test", None)
    if not callable(fn):
        print("__VERSE_JSON__:" + json.dumps({"ok": False, "error": "missing callable self_test()"}))
        sys.exit(0)
    res = fn() if len(inspect.signature(fn).parameters) == 0 else fn({})
    ok = (res is not False) and (not isinstance(res, dict) or res.get("passed") is not False)
    print("__VERSE_JSON__:" + json.dumps({"ok": bool(ok), "result": str(res)[:220]}))
else:
    errors, checked = [], 0
    for fn_name in ("check_feasible", "project_candidate", "score_candidate"):
        fn = getattr(mod, fn_name, None)
        if not callable(fn):
            continue
        np_cnt = len(inspect.signature(fn).parameters)
        for idx, row in enumerate(req.get("records") or []):
            try:
                out = fn(row.get("candidate") or {}, row.get("result") or {}) if np_cnt >= 2 else fn(row.get("candidate") or {})
                checked += 1
                if fn_name == "score_candidate" and isinstance(out, (int, float)) and not math.isfinite(float(out)):
                    errors.append(f"{fn_name}[{idx}] non-finite {out}")
            except Exception as exc:
                errors.append(f"{fn_name}[{idx}] {type(exc).__name__}: {exc}")
    print("__VERSE_JSON__:" + json.dumps({"ok": not errors, "checked": checked, "errors": errors}))
"""


def _run_iso(req: dict[str, Any], timeout_sec: float = 10.0) -> tuple[bool, dict[str, Any], str]:
    env = {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    if "PATH" in os.environ:
        env["PATH"] = os.environ["PATH"]
    with tempfile.TemporaryDirectory(prefix="verse_iso_") as tmp_s:
        proc = subprocess.Popen(
            [sys.executable, "-I", "-c", _ISO_DRIVER],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=tmp_s, env=env,
        )
        try:
            out, err = proc.communicate(input=json.dumps({**req, "timeout_sec": timeout_sec}), timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            return False, {}, f"timeout after {timeout_sec:.1f}s"
        if proc.returncode != 0:
            return False, {}, f"rc={proc.returncode}: {(err or out or '').strip().splitlines()[-1:]}"
        for line in reversed((out or "").splitlines()):
            if line.startswith("__VERSE_JSON__:"):
                parsed = json.loads(line[len("__VERSE_JSON__:"):])
                return bool(parsed.get("ok")), parsed, str(parsed.get("error") or "; ".join(parsed.get("errors") or ()))
        return False, {}, "missing __VERSE_JSON__ marker"


def main() -> int:
    ap = argparse.ArgumentParser(description="VERSE 0-Oracle pre-submission verification")
    ap.add_argument("--candidate-dir", required=True)
    ap.add_argument("--parent-dir", required=True)
    ap.add_argument("--trace-dir", default="")
    ap.add_argument("--inner-root", default="")
    ap.add_argument("--max-thin-mem-chars", type=int, default=1200)
    ap.add_argument("--timeout-sec", type=float, default=10.0)
    args = ap.parse_args()

    cdir, pdir = Path(args.candidate_dir).resolve(), Path(args.parent_dir).resolve()
    tdir = Path(args.trace_dir).resolve() if args.trace_dir else None
    if args.inner_root:
        os.environ["METRON_INNER_HARNESSES_DIR"] = str(Path(args.inner_root).resolve())
    errors: list[str] = []
    checks: dict[str, Any] = {}

    meta: dict[str, Any] = {}
    if not (cdir / "meta.json").is_file():
        errors.append("missing candidate meta.json")
    else:
        try:
            meta = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
            if not meta.get("branch_id") or not meta.get("parent_id"):
                errors.append("meta.json must specify non-empty branch_id and parent_id")
            checks["meta"] = {"branch_id": meta.get("branch_id"), "parent_id": meta.get("parent_id")}
        except Exception as exc:
            errors.append(f"invalid meta.json: {exc}")

    thin_txt = (cdir / "thin_mem.md").read_text(encoding="utf-8") if (cdir / "thin_mem.md").is_file() else ""
    checks["thin_mem_chars"] = len(thin_txt)
    if len(thin_txt) > int(args.max_thin_mem_chars):
        errors.append(f"thin_mem.md exceeds limit: {len(thin_txt)} > {args.max_thin_mem_chars}")

    oob_hits = [
        f"{fp.relative_to(cdir)} contains forbidden token '{tok}'"
        for fp in sorted(cdir.rglob("*"))
        if fp.is_file() and fp.suffix in (".py", ".md", ".json")
        for tok in FORBIDDEN_TOKENS
        if tok in fp.read_text(encoding="utf-8", errors="ignore").lower()
    ]
    errors.extend(oob_hits)
    checks["oob_scan_clean"] = not oob_hits

    chain_dirs: list[Path] = [pdir]
    h_py = cdir / "harness.py"
    if not h_py.is_file():
        errors.append("missing candidate harness.py")
    else:
        try:
            ast.parse(h_py.read_text(encoding="utf-8"), filename=str(h_py))
            from metron.actor.inner_harness import load_inner_harness_instance
            from metron.core.harbor import HarborTaskSpec

            extra_roots = [pdir.parent] + ([Path(args.inner_root).resolve()] if args.inner_root else [])
            inst = load_inner_harness_instance(cdir, extra_roots=extra_roots)
            p_inst = load_inner_harness_instance(pdir, extra_roots=extra_roots)
            chain_dirs = [Path(d).resolve() for d in getattr(inst, "chain_dirs", (pdir,)) if Path(d).resolve() != cdir] or [pdir]
            if not issubclass(type(inst), type(p_inst)):
                errors.append(f"harness.py class {type(inst).__name__} does not subclass {type(p_inst).__name__}")
            for meth in ("prepare_workspace", "build_prompt", "solve", "post_process_trace"):
                if not callable(getattr(inst, meth, None)):
                    errors.append(f"harness missing callable method: {meth}")
            with tempfile.TemporaryDirectory(prefix="verse_smoke_") as smoke_s:
                sp = Path(smoke_s)
                (sp / "env").mkdir()
                (sp / "env" / "candidate_schema.json").write_text("{}", encoding="utf-8")
                (sp / "verify.py").write_text("def verify(c): return {'passed': False}\n", encoding="utf-8")
                mock_t = HarborTaskSpec(
                    sp, "__verse_smoke__", str(meta.get("domain_cluster") or "general"),
                    "blackbox_discovery", "T2", "# Smoke\n", {"type": "object", "properties": {}},
                    sp / "env", sp / "verify.py", None, None, None,
                )
                mf = inst.prepare_workspace(mock_t, sp / "work")
                pr = inst.build_prompt(mock_t, sp / "work", 10, manifest=mf)
                if not isinstance(pr, str) or len(pr) < 40:
                    errors.append("harness.build_prompt returned empty/too-short prompt")
            checks["harness_subclass"] = {
                "class": type(inst).__name__, "parent_class": type(p_inst).__name__,
                "issubclass": issubclass(type(inst), type(p_inst)),
            }
        except Exception as exc:
            errors.append(f"harness_load_or_smoke_failed: {type(exc).__name__}: {exc}")

    asset_res: dict[str, Any] = {}
    extra_p = [
        str(cdir), str(cdir / "tools"), str(cdir / "policies"),
        *(p_s for anc in reversed(chain_dirs) for p_s in (str(anc), str(anc / "tools"), str(anc / "policies"))),
    ]
    for sub in ("tools", "policies"):
        sdir = cdir / sub
        if not sdir.is_dir():
            continue
        for pyf in sorted(sdir.glob("*.py")):
            if pyf.name.startswith("_"):
                continue
            rel = f"{sub}/{pyf.name}"
            try:
                ast.parse(pyf.read_text(encoding="utf-8"), filename=str(pyf))
            except SyntaxError as exc:
                errors.append(f"syntax_error in {rel}: {exc}")
                asset_res[rel] = {"ok": False, "error": str(exc)}
                continue
            ok, res, err = _run_iso({"mode": "self_test", "module_path": str(pyf), "extra_paths": extra_p}, float(args.timeout_sec))
            asset_res[rel] = {"ok": ok, "detail": res.get("result") if ok else err}
            if not ok:
                errors.append(f"self_test_failed in {rel}: {err}")
    checks["assets_self_test"] = asset_res

    skill_checks: dict[str, Any] = {}
    if (cdir / "skills").is_dir():
        try:
            from metron.actor.skill_contract import parse_and_validate_skill_md
        except ImportError:
            parse_and_validate_skill_md = None
        if callable(parse_and_validate_skill_md):
            sroot = cdir / "skills"
            for md_p in sorted(sroot.rglob("*.md")):
                rel_s = md_p.relative_to(cdir).as_posix()
                valid_loc = (md_p.parent == sroot and not md_p.name.startswith("_")) or (
                    md_p.parent.parent == sroot and md_p.name == "SKILL.md" and not md_p.parent.name.startswith("_")
                )
                if not valid_loc:
                    skill_checks[rel_s] = {"ok": False, "errors": ["invalid_skill_path: use skills/<id>/SKILL.md"]}
                    errors.append(f"skill_contract_invalid in {rel_s}: invalid_skill_path: use skills/<id>/SKILL.md")
                    continue
                sid = md_p.parent.name if md_p.parent != sroot else md_p.stem
                _, s_errs = parse_and_validate_skill_md(md_p.read_text(encoding="utf-8"), skill_id=sid, path=md_p)
                skill_checks[rel_s] = {"ok": not s_errs, "errors": list(s_errs)}
                for se in s_errs:
                    errors.append(f"skill_contract_invalid in {rel_s}: {se}")
    checks["skills_contracts"] = skill_checks

    if (cdir / "policies").is_dir() and any((cdir / "policies" / fn).is_file() for fn in ("solve_graph.py", "solve_graph.json")):
        try:
            from metron.actor.solve_graph import load_solve_graph

            sg_spec, sg_errs = load_solve_graph(cdir)
            checks["solve_graph"] = {"ok": not sg_errs, "graph_id": sg_spec.graph_id, "errors": list(sg_errs)}
            for sge in sg_errs:
                errors.append(f"solve_graph_invalid: {sge}")
        except Exception as exc:
            checks["solve_graph"] = {"ok": False, "errors": [str(exc)]}
            errors.append(f"solve_graph_invalid: {exc}")

    replay_sum: dict[str, Any] = {"records_loaded": 0, "policies_replayed": 0, "checks_run": 0}
    records: list[dict[str, Any]] = []
    if tdir and (tdir / "mcp_ledger.jsonl").is_file():
        for raw in (tdir / "mcp_ledger.jsonl").read_text(encoding="utf-8").splitlines():
            if raw.strip().startswith("{"):
                try:
                    rec = json.loads(raw)
                    if rec.get("event") == "eval":
                        records.append(rec)
                except json.JSONDecodeError:
                    pass
    replay_sum["records_loaded"] = len(records)
    if records and (cdir / "policies").is_dir():
        for pyf in sorted((cdir / "policies").glob("*.py")):
            if pyf.name.startswith("_"):
                continue
            ok, res, err = _run_iso(
                {"mode": "replay", "module_path": str(pyf), "records": records[:5], "extra_paths": extra_p},
                float(args.timeout_sec),
            )
            replay_sum["policies_replayed"] += 1
            replay_sum["checks_run"] += int(res.get("checked", 0))
            if not ok:
                errors.append(f"historical_replay_failed in policies/{pyf.name}: {err}")

    verdict = {"passed": not errors, "errors": errors, "checks": checks, "replay_summary": replay_sum}
    print(json.dumps(verdict, ensure_ascii=False))
    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


@dataclass(frozen=True)
class PreVerifyResult:
    """Result of VERSE 0-Oracle pre-submission verification."""

    passed: bool
    errors: tuple[str, ...] = ()
    checks: dict[str, Any] = field(default_factory=dict)
    replay_summary: dict[str, Any] = field(default_factory=dict)
    wall_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["errors"] = list(self.errors)
        return d


def prescribe_skill_plumber_action(
    skill_attribution: Mapping[str, Any] | None = None,
    compilable_clusters: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Translate SkillPlumber 4-state attribution + AST scratch clusters into exact Outer surgery."""
    if compilable_clusters:
        names = [str(c.get("suggested_tool_name") or c.get("func_name") or c.get("name") or "helper") for c in compilable_clusters]
        return {
            "action": "compile_scratch_to_tool_and_reverse_slim_skill",
            "target_substrate": "tools",
            "compilable_functions": names,
            "reason": f"Repeated AST-isomorphic scratch helpers {names} detected; compile into tools/<name>.py with <5s self_test() and reverse-slim SKILL.md.",
        }
    attr = dict(skill_attribution or {})
    state = str(attr.get("state") or "")
    had_skills = bool(attr.get("skill_id") or attr.get("had_skills") or int(attr.get("available_skills", 0) or 0) > 0)
    if state == "not_triggered" and had_skills:
        return {
            "action": "refine_skill_when_predicate",
            "target_substrate": "skills",
            "reason": "Applicable SKILL.md was not_triggered; refine `when` expression without global prompt edits.",
        }
    if state == "ignored" or bool(attr.get("late_falsified", False)):
        return {
            "action": "tighten_skill_contract_and_falsify_if",
            "target_substrate": "skills",
            "reason": "SKILL.md was ignored or falsified late; sharpen `hypothesis` and fast-probe `falsify_if` threshold.",
        }
    if state == "falsified_cleanly":
        return {
            "action": "propose_orthogonal_skill_or_tool",
            "target_substrate": "skills",
            "reason": "Active SKILL.md falsified cleanly via fast probe; synthesize an orthogonal skill/tool for this regime.",
        }
    if state == "adopted_and_helped":
        return {
            "action": "preserve_skill_refine_margin",
            "target_substrate": "tools",
            "reason": "Active SKILL.md helped; preserve contract and refine local quantitative tools/policies.",
        }
    return {
        "action": "diagnose_and_synthesize_contract_or_tool",
        "target_substrate": "skills",
        "reason": "No prior skill triggered; synthesize a falsifiable SKILL.md micro-contract or calibrated tool.",
    }


def init_outer_harness_v0(archive: MetronArchive, *, overwrite: bool = False) -> Path:
    """Write editable `outer_harnesses/outer_v0/` files cleanly separated from `kernel/`."""
    outer_dir = archive.outer_harnesses_dir / "outer_v0"
    pre_dir = outer_dir / "pre_verify_tools"
    if (pre_dir / "replay_check.py").is_file() and not overwrite:
        return outer_dir
    pre_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "outer_id": "outer_v0", "parent_id": None, "status": "ACTIVE",
        "meta_val_gain": 0.0, "phantom_edit_rate": 0.0, "adopted_mutation_rate": 0.0,
    }
    (outer_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (outer_dir / "diagnose_prompt.md").write_text(DIAGNOSE_PROMPT_MD, encoding="utf-8")
    (outer_dir / "propose_prompt.md").write_text(PROPOSE_PROMPT_MD, encoding="utf-8")
    (outer_dir / "router_policy.py").write_text(ROUTER_POLICY_PY, encoding="utf-8")
    (pre_dir / "replay_check.py").write_text(REPLAY_CHECK_PY, encoding="utf-8")
    if "outer_v0" not in archive.latest_node_states(kind="outer_harness"):
        archive.record_lineage(
            LineageRecord(
                node_id="outer_v0", parent_id=None, kind="outer_harness", domain_cluster="*",
                aligned_verifier_digest="*", score=0.0, cost=0.0, status="ACTIVE",
                summary="Initial editable Outer-Harness (O0) with VERSE replay_check pre-verifier.",
                path=archive.rel_path(outer_dir),
            )
        )
    return outer_dir


def load_router_policy_module(outer_dir: str | Path) -> ModuleType:
    rp = Path(outer_dir).resolve() / "router_policy.py"
    if not rp.is_file():
        raise FileNotFoundError(f"router_policy.py missing in {outer_dir}")
    mod_name = f"_metron_outer_router_{rp.parent.name}_{threading.get_ident()}_{time.monotonic_ns()}"
    spec = importlib.util.spec_from_file_location(mod_name, str(rp))
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load {rp}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def run_verse_pre_verify(
    outer_dir: str | Path, *, candidate_dir: str | Path, parent_dir: str | Path,
    trace_dir: str | Path | None = None, inner_root: str | Path | None = None,
    max_thin_mem_chars: int = 1200, timeout_sec: float = 30.0,
) -> PreVerifyResult:
    """Run editable `outer_v*/pre_verify_tools/replay_check.py` at 0 Oracle cost."""
    t0 = time.perf_counter()
    script = Path(outer_dir).resolve() / "pre_verify_tools" / "replay_check.py"
    if not script.is_file():
        return PreVerifyResult(False, (f"missing replay_check.py at {script}",))
    cmd = [
        sys.executable, str(script),
        "--candidate-dir", str(Path(candidate_dir).resolve()),
        "--parent-dir", str(Path(parent_dir).resolve()),
        "--max-thin-mem-chars", str(int(max_thin_mem_chars)),
        "--timeout-sec", str(min(15.0, max(3.0, float(timeout_sec) / 2.0))),
    ]
    if trace_dir is not None:
        cmd.extend(["--trace-dir", str(Path(trace_dir).resolve())])
    if inner_root is not None:
        cmd.extend(["--inner-root", str(Path(inner_root).resolve())])
    env = dict(os.environ)
    repo_src = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = repo_src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=max(5.0, float(timeout_sec)), check=False)
    except subprocess.TimeoutExpired:
        return PreVerifyResult(False, (f"verse_replay_check timed out after {timeout_sec:.1f}s",), wall_sec=round(time.perf_counter() - t0, 3))
    dt = round(time.perf_counter() - t0, 3)
    for line in reversed((proc.stdout or "").splitlines()):
        if line.strip().startswith("{"):
            try:
                p = json.loads(line)
                return PreVerifyResult(
                    bool(p.get("passed", False)), tuple(str(e) for e in (p.get("errors") or ())),
                    dict(p.get("checks") or {}), dict(p.get("replay_summary") or {}), dt,
                )
            except json.JSONDecodeError:
                pass
    return PreVerifyResult(False, (f"verse_parse_error: {(proc.stderr or proc.stdout or '')[-260:]}",), wall_sec=dt)
