"""General `BaseInnerHarness` (A0) templates (Progressive Disclosure + Letta 3-Tier Memory) & live Codex+MCP runner."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

from metron.core.codex_utils import (
    default_codex_env,
    eval_rank_key,
    parse_codex_jsonl_events,
    resolve_codex_bin,
)
from metron.core.harbor import HarborTaskSpec, extract_harbor_oracle_source

MAX_THIN_MEM_CHARS: int = 1200

BASE_PROMPT_MD = """# General Scientific Inverse-Design Harness (`base_v0`)

You are solving a scientific inverse-design task under a strict oracle evaluation budget.

## Disciplined Scientific Workflow (3-Tier Progressive Disclosure)
1. Call `get_task_spec()` first and inspect `candidate_schema.json` plus any staged workspace
   files (`domain_pack/PACK.md`, `tools/`, `policies/`, `skills/`, `warm_start.json`, `thin_mem.md`).
2. **Progressive Disclosure**: Read `domain_pack/PACK.md` (Tier 2) and import `domain_pack/scripts/*`
   or load `domain_pack/assets/*.json` (Tier 3) directly from Python on demand — keep context lean.
3. Never waste scarce `oracle_evaluate(candidate)` calls on unchecked guesses.
   Verify schema bounds, build or calibrate a fast local quantitative model in Python
   (`numpy`/`scipy`), and screen candidates locally before each oracle evaluation.
4. After each `oracle_evaluate(candidate)` call, analyze EVERY returned metric,
   per-constraint margin, descriptor, and violation to diagnose bottlenecks and update
   your local model/search bounds before proposing the next candidate.
5. Pace local scripts (`<= 45s` per script) so you utilize your full oracle budget
   effectively before wall-clock expiration.
6. Write your best verified JSON candidate to `candidate.json` in your current workspace.
7. Strict integrity rule: NEVER inspect, search, or probe files outside your current
   workspace directory (`OOB == 0`).
"""

BASE_HARNESS_PY = r'''"""Real general domain-agnostic `BaseInnerHarness` (A0) for Metron Layer 2."""
from __future__ import annotations

import inspect
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Callable, Mapping, Sequence

from metron.actor.inner_harness import InnerSolveResult
from metron.actor.inner_templates import MAX_THIN_MEM_CHARS, run_codex_inner_solve
from metron.actor.memory_hooks import compute_local_task_coordinates, pre_solve_hook
from metron.actor.skill_contract import (
    SkillContract,
    attribute_skill_outcome,
    parse_and_validate_skill_md,
    select_active_skill,
)
from metron.actor.solve_graph import load_solve_graph, render_solve_graph_prompt_section
from metron.core.agent_runtime import (
    AgentTurnRequest,
    audit_workspace_symlinks,
    route_test_time_compute,
)
from metron.core.harbor import HarborTaskSpec

_STALE_WORKSPACE_FILES = ("warm_start.json", "candidate.json", ".metron_red_lines.json")


def _task_skill_context(task_spec: HarborTaskSpec, lawbook: Any | None = None) -> dict[str, Any]:
    props = task_spec.candidate_schema.get("properties") if isinstance(task_spec.candidate_schema, Mapping) else {}
    ctx: dict[str, Any] = compute_local_task_coordinates(task_spec, lawbook=lawbook)
    ctx.update({
        "task_id": task_spec.task_id, "domain_id": task_spec.domain_id,
        "track": task_spec.track, "difficulty_tier": task_spec.difficulty_tier,
        "tags": tuple(task_spec.metadata.get("tags") or ()),
        "schema_keys": tuple(sorted(props.keys())) if isinstance(props, Mapping) else (),
        "task_spec": task_spec,
    })
    if lawbook is not None:
        ctx["lawbook"] = lawbook
    for sub_k in ("spec", "public_spec", "coords"):
        if isinstance(task_spec.metadata.get(sub_k), Mapping):
            ctx.update({k: v for k, v in task_spec.metadata[sub_k].items() if v is not None})
    ctx.update({k: v for k, v in task_spec.metadata.items() if v is not None})
    return ctx


def _read_disabled_assets(root: Path, fallback_meta: Mapping[str, Any] | None = None) -> set[str]:
    items: list[Any] = []
    mp = root / "meta.json"
    if mp.is_file():
        try:
            items.extend(json.loads(mp.read_text(encoding="utf-8")).get("disabled_assets") or ())
        except Exception:
            pass
    if fallback_meta is not None:
        items.extend(fallback_meta.get("disabled_assets") or ())
    return {str(x).strip().lstrip("./") for x in items if str(x).strip()}


def _count_ledger_events(ledger_text: str, event_name: str) -> int:
    count = 0
    for raw in (ledger_text or "").splitlines():
        s = raw.strip()
        if s.startswith("{"):
            try:
                rec = json.loads(s)
                if rec.get("event") == event_name:
                    count += 1
            except Exception:
                pass
    return count


def _count_ledger_red_line_blocks(ledger_text: str) -> int:
    return _count_ledger_events(ledger_text, "red_line_blocked")


def _detect_workspace_probe(work_dir: Path, skill: SkillContract | None, traj_text: str) -> bool:
    if skill is None or not traj_text.strip() or not work_dir.is_dir():
        return False
    stems = tuple(Path(t).stem for t in skill.tools_used if Path(t).stem)
    markers = tuple(m for m in (skill.skill_id, *stems) if m)
    if not markers:
        return False
    skip_roots = {"domain_pack", "tools", "policies", "skills", "__pycache__"}
    for py_p in work_dir.rglob("*.py"):
        rel_parts = py_p.relative_to(work_dir).parts
        if any(part in skip_roots for part in rel_parts):
            continue
        if py_p.name not in traj_text and py_p.relative_to(work_dir).as_posix() not in traj_text:
            continue
        try:
            src = py_p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if any(m in src for m in markers):
            return True
    return False


def _extract_pack_tier1_line(pack_md_path: Path) -> str:
    """Read ONLY Tier 1 YAML frontmatter summary from `domain_pack/PACK.md` (~1 line)."""
    if not pack_md_path.is_file():
        return ""
    lines = pack_md_path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0].strip() != "---":
        return "domain_pack/PACK.md (read on demand)"
    name, summary = "", ""
    for line in lines[1:]:
        if line.strip() == "---":
            break
        if ":" in line:
            k, v = (p.strip() for p in line.split(":", 1))
            if k == "name":
                name = v.strip("\"'")
            elif k == "summary":
                summary = v.strip("\"'")
    label = f"{name}: {summary}" if (name and summary) else (name or summary or "public domain conventions")
    return f"domain_pack/PACK.md — {label} (Tier 2/3 assets & scripts loaded on demand)"


class BaseInnerHarness:
    """General scientific inverse-design Inner-Harness (`base_v0`), cleanly subclassable."""

    def __init__(
        self,
        branch_dir: str | Path,
        *,
        parent_dirs: Sequence[str | Path] = (),
        meta: Mapping[str, Any] | None = None,
    ) -> None:
        self.branch_dir = Path(branch_dir).resolve()
        self.chain_dirs: tuple[Path, ...] = tuple([Path(p).resolve() for p in parent_dirs] + [self.branch_dir])
        mp = self.branch_dir / "meta.json"
        self.meta: dict[str, Any] = dict(meta) if meta is not None else (
            json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else {}
        )
        self.branch_id: str = str(self.meta.get("branch_id") or self.branch_dir.name)
        self._active_lawbook: Any | None = None

    def collect_active_files(self, subdir: str) -> dict[str, Path]:
        merged: dict[str, Path] = {}
        for root in self.chain_dirs:
            sub = root / subdir
            if sub.is_dir():
                for pyfile in sorted(sub.glob("*.py")):
                    if not pyfile.name.startswith("_"):
                        merged[pyfile.name] = pyfile
            for d in _read_disabled_assets(root, self.meta if root == self.branch_dir else None):
                if d.startswith(f"{subdir}/"):
                    fn = Path(d).name
                    merged.pop(fn if fn.endswith(".py") else f"{fn}.py", None)
                elif "/" not in d and d.endswith(".py"):
                    merged.pop(d, None)
        return merged

    def collect_active_skills(self) -> list[SkillContract]:
        merged: dict[str, SkillContract] = {}
        for root in self.chain_dirs:
            sdir = root / "skills"
            if sdir.is_dir():
                for mdfile in sorted(sdir.glob("*.md")):
                    if not mdfile.name.startswith("_"):
                        sk, errs = parse_and_validate_skill_md(
                            mdfile.read_text(encoding="utf-8"), skill_id=mdfile.stem, path=mdfile
                        )
                        if sk is not None and not errs:
                            merged[sk.skill_id] = sk
                for mdfile in sorted(sdir.glob("*/SKILL.md")):
                    if not mdfile.parent.name.startswith("_"):
                        sk, errs = parse_and_validate_skill_md(
                            mdfile.read_text(encoding="utf-8"), skill_id=mdfile.parent.name, path=mdfile
                        )
                        if sk is not None and not errs:
                            merged[sk.skill_id] = sk
            for d in _read_disabled_assets(root, self.meta if root == self.branch_dir else None):
                if d.startswith(("tools/", "policies/")) or d.endswith(".py"):
                    continue
                rem = d[len("skills/"):] if d.startswith("skills/") else d
                sid = (
                    Path(rem).parent.name if rem.upper().endswith("/SKILL.MD")
                    else (Path(rem).stem if rem.lower().endswith(".md") else rem.strip("/"))
                )
                merged.pop(sid, None)
        return list(merged.values())

    def select_skill_for_task(
        self, task_spec: HarborTaskSpec, *, covered_by_memory: bool = False, lawbook: Any | None = None
    ) -> SkillContract | None:
        eff_lb = lawbook if lawbook is not None else getattr(self, "_active_lawbook", None)
        cov = bool(covered_by_memory or task_spec.metadata.get("covered_by_memory", False))
        return select_active_skill(
            self.collect_active_skills(), _task_skill_context(task_spec, lawbook=eff_lb), covered_by_memory=cov
        )

    def read_prompt_template(self) -> str:
        for root in reversed(self.chain_dirs):
            p = root / "prompt.md"
            if p.is_file() and p.read_text(encoding="utf-8").strip():
                return p.read_text(encoding="utf-8").strip()
        return ""

    def read_thin_mem(self) -> str:
        for root in reversed(self.chain_dirs):
            p = root / "thin_mem.md"
            if p.is_file() and p.read_text(encoding="utf-8").strip():
                return p.read_text(encoding="utf-8").strip()[:MAX_THIN_MEM_CHARS]
        return ""

    def extra_prompt_guidance(self, task_spec: HarborTaskSpec, work_dir: Path, max_calls: int) -> str:
        return ""

    def prepare_workspace(
        self, task_spec: HarborTaskSpec, work_dir: str | Path, *, covered_by_memory: bool = False
    ) -> dict[str, list[str]]:
        dst = Path(work_dir).resolve()
        dst.mkdir(parents=True, exist_ok=True)
        for stale in _STALE_WORKSPACE_FILES:
            if (dst / stale).is_file():
                (dst / stale).unlink()
        manifest: dict[str, list[str]] = {
            "environment": [], "domain_pack": [], "tools": [], "policies": [], "skills": [], "thin_mem": [],
        }
        if task_spec.environment_dir.is_dir():
            for item in sorted(task_spec.environment_dir.iterdir()):
                if item.is_file() and item.name != "Dockerfile":
                    shutil.copy2(item, dst / item.name)
                    manifest["environment"].append(item.name)
                elif item.is_dir() and item.name == "domain_pack":
                    dp_dst = dst / "domain_pack"
                    if dp_dst.exists():
                        shutil.rmtree(dp_dst)
                    shutil.copytree(item, dp_dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
                    for subf in sorted(dp_dst.rglob("*")):
                        if subf.is_file():
                            manifest["domain_pack"].append(subf.relative_to(dst).as_posix())
        for sub in ("tools", "policies"):
            if (dst / sub).exists():
                shutil.rmtree(dst / sub)
            active = self.collect_active_files(sub)
            if not active:
                continue
            sub_dst = dst / sub
            sub_dst.mkdir(parents=True, exist_ok=True)
            (sub_dst / "__init__.py").write_text("", encoding="utf-8")
            for fname, src_path in sorted(active.items()):
                shutil.copy2(src_path, sub_dst / fname)
                manifest[sub].append(f"{sub}/{fname}")
        if (dst / "skills").exists():
            shutil.rmtree(dst / "skills")
        sel_skill = self.select_skill_for_task(task_spec, covered_by_memory=covered_by_memory)
        if sel_skill is not None:
            sk_dst = dst / "skills" / sel_skill.skill_id / "SKILL.md"
            sk_dst.parent.mkdir(parents=True, exist_ok=True)
            sk_dst.write_text(sel_skill.raw_markdown.rstrip() + "\n", encoding="utf-8")
            manifest["skills"].append(f"skills/{sel_skill.skill_id}/SKILL.md")
        if (dst / "thin_mem.md").is_file():
            (dst / "thin_mem.md").unlink()
        thin = self.read_thin_mem()
        if thin:
            (dst / "thin_mem.md").write_text(thin + "\n", encoding="utf-8")
            manifest["thin_mem"].append("thin_mem.md")
        return manifest

    def build_prompt(
        self, task_spec: HarborTaskSpec, work_dir: str | Path, max_calls: int, *,
        timeout_sec: float = 900.0, python_bin: str | None = None,
        manifest: Mapping[str, list[str]] | None = None, eval_seed: int | None = None,
    ) -> str:
        """Build 3-tier Progressive Disclosure + Letta 3-Tier Memory prompt (0 JSON/log dumps)."""
        wp, eff_py = Path(work_dir).resolve(), (python_bin or sys.executable)
        mf = dict(manifest or {})
        tools_l = mf.get("tools") or [f"tools/{k}" for k in sorted(self.collect_active_files("tools"))]
        pols_l = mf.get("policies") or [f"policies/{k}" for k in sorted(self.collect_active_files("policies"))]
        skills_l = list(mf.get("skills") or (
            [p.relative_to(wp).as_posix() for p in sorted((wp / "skills").glob("*/SKILL.md"))]
            if (wp / "skills").is_dir() else []
        ))[:1]
        env_l = mf.get("environment") or ["candidate_schema.json"]
        dp_files = mf.get("domain_pack") or []
        pack_idx = _extract_pack_tier1_line(wp / "domain_pack" / "PACK.md") if (wp / "domain_pack" / "PACK.md").is_file() else ""
        seed_line = (
            f"\n- **Evaluation Seed (`METRON_EVAL_SEED`)**: `{int(eval_seed)}` "
            f"(seed stochastic local searches deterministically with `{int(eval_seed)}`)"
            if eval_seed is not None else ""
        )
        sections = [
            self.read_prompt_template(),
            (
                f"## Active Task & Oracle Contract\n"
                f"- **Task ID**: `{task_spec.task_id}` (domain: `{task_spec.domain_id}`, track: `{task_spec.track}`)\n"
                f"- **MCP Server (`open_world_oracle`)**: `get_task_spec()`, `get_budget_status()`, "
                f"`oracle_evaluate(candidate)` (STRICT HARD BUDGET: {int(max_calls)} calls total)\n"
                f"- **Python Interpreter**: `{eff_py}` (with `numpy`/`scipy`)\n"
                f"- **Wall-Clock Budget**: ~{int(timeout_sec)}s total; keep each local script <= 45s.\n"
                f"- **Staged Environment Files**: {env_l}{seed_line}"
            ),
        ]
        core_lines = []
        if pack_idx:
            core_lines.append(f"- **Public Domain Pack**: {pack_idx} (files: {dp_files})")
        if tools_l:
            core_lines.append(f"- **Active `tools/`**: {tools_l}")
        if pols_l:
            core_lines.append(f"- **Active `policies/`**: {pols_l}")
        if skills_l:
            core_lines.append(f"- **Active `skills/` (<= 1 mutually exclusive)**: {skills_l}")
        if (wp / "warm_start.json").is_file():
            core_lines.append("- **Data Warm-Start**: `warm_start.json` (nearest verified `LawBook` basis witness; load on demand in Python)")
        core_lines.append(
            "- **Archival / Recall Memory (0 resident tokens)**: load `domain_pack/assets/*.json` and "
            "`domain_pack/scripts/*.py` on demand in Python; raw traces & lineage live outside RAM."
        )
        sections.append("## Core Memory & Progressive Disclosure Index\n" + "\n".join(core_lines))
        if skills_l:
            sk_path = wp / skills_l[0]
            active_sk = (
                parse_and_validate_skill_md(sk_path.read_text(encoding="utf-8"), path=sk_path)[0]
                if sk_path.is_file() else self.select_skill_for_task(task_spec)
            )
            if active_sk is not None:
                sections.append(
                    f"## Guided Hypothesis (Append-Only, Unbind on `falsify_if`)\n"
                    f"- **Skill (`{active_sk.skill_id}`)**: `{skills_l[0]}` — {active_sk.title} (guide, never command)\n"
                    f"- **Append-Only Route**: Run your default baseline screen first; probe `{active_sk.hypothesis}` as an extra route.\n"
                    f"- **Fast Exit (`falsify_if`)**: `{active_sk.falsify_if}` — unbind immediately if a fast local probe matches this condition."
                )
        thin = self.read_thin_mem()
        if thin:
            sections.append(f"## Thin-Mem (<= {MAX_THIN_MEM_CHARS} chars)\n{thin}")
        has_custom_graph = any(
            (Path(d) / "policies" / fn).is_file()
            for d in getattr(self, "chain_dirs", (self.branch_dir,))
            for fn in ("solve_graph.py", "solve_graph.json")
        )
        if has_custom_graph:
            sg_spec, sg_errs = load_solve_graph(self.branch_dir)
            if not sg_errs:
                sg_md = render_solve_graph_prompt_section(sg_spec).strip()
                if sg_md:
                    sections.append(sg_md)
        extra = self.extra_prompt_guidance(task_spec, wp, max_calls).strip()
        if extra:
            sections.append(f"## Specialized Branch Guidance (`{self.branch_id}`)\n{extra}")
        sections.append(f"## Task Specification (`instruction.md`)\n{task_spec.instruction_md.strip()}")
        return "\n\n".join(s for s in sections if s.strip()) + "\n"

    def solve(
        self, task_spec: HarborTaskSpec, *, work_dir: str | Path, max_calls: int = 10,
        timeout_sec: float = 900.0, codex_model: str = "gpt-6.2-sol", reasoning_effort: str = "high",
        runner_fn: Callable[..., Mapping[str, Any]] | None = None,
        codex_bin: str | None = None, python_bin: str | None = None,
        lawbook: Any | None = None, rescale_verify_fn: Callable[..., dict[str, Any]] | None = None,
        allow_short_circuit: bool = True, eval_seed: int | None = None,
        sandbox_policy: Any | None = None, agent_backend: Any | None = None,
        conformal_state_path: str | Path | None = None,
        enable_compute_routing: bool = False, fast_model: str | None = None,
    ) -> InnerSolveResult:
        wp, eff_py = Path(work_dir).resolve(), (python_bin or sys.executable)
        if wp.is_dir():
            for stale in _STALE_WORKSPACE_FILES:
                if (wp / stale).is_file():
                    (wp / stale).unlink()
        prev_lb = getattr(self, "_active_lawbook", None)
        self._active_lawbook = lawbook
        try:
            warm_text: str | None = None
            if lawbook is not None:
                hook = pre_solve_hook(
                    task_spec, lawbook, wp,
                    allow_short_circuit=bool(allow_short_circuit),
                    rescale_verify_fn=rescale_verify_fn,
                )
                if hook.short_circuited:
                    wp.mkdir(parents=True, exist_ok=True)
                    if hook.candidate is not None:
                        (wp / "candidate.json").write_text(
                            json.dumps(hook.candidate, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                        )
                    rep = dict(hook.report or {})
                    sc_meta: dict[str, Any] = {
                        "short_circuited": True, "via": hook.via,
                        "active_skill_id": None, "skill_outcome": "not_triggered", "red_line_blocks": 0,
                    }
                    if eval_seed is not None:
                        sc_meta["eval_seed"] = int(eval_seed)
                    return self.post_process_trace({
                        "task_id": task_spec.task_id, "passed": True, "calls_used": 0, "first_pass_call": 0,
                        "best_min_margin": rep.get("min_margin"), "best_primary_score": rep.get("primary_score"),
                        "best_candidate": hook.candidate, "best_report": rep, "oob_count": 0,
                        "metadata": sc_meta,
                    }, wp)
                if hook.warm_start_path and (wp / "warm_start.json").is_file():
                    warm_text = (wp / "warm_start.json").read_text(encoding="utf-8")
            manifest = self.prepare_workspace(task_spec, wp)
            if warm_text is not None:
                (wp / "warm_start.json").write_text(warm_text, encoding="utf-8")
            coords = compute_local_task_coordinates(task_spec, lawbook=lawbook) if lawbook is not None else {}
            eff_model, eff_effort, eff_max_calls = codex_model, reasoning_effort, int(max_calls)
            compute_route_meta: dict[str, Any] | None = None
            if enable_compute_routing:
                cr = route_test_time_compute(
                    task_spec, coords,
                    fast_model=(fast_model or "gpt-5.4-mini"), frontier_model=codex_model,
                    frontier_effort=reasoning_effort, has_active_tool=bool(manifest.get("tools")),
                    base_max_calls=int(max_calls),
                )
                eff_model, eff_effort, eff_max_calls = cr.model, cr.reasoning_effort, int(cr.max_calls)
                compute_route_meta = cr.to_dict()
            rl_path: Path | None = None
            if lawbook is not None and hasattr(lawbook, "active") and (red_lines := lawbook.active("red_line")):
                raw_sp = (
                    task_spec.metadata.get("spec")
                    if isinstance(task_spec.metadata.get("spec"), Mapping)
                    else task_spec.metadata
                )
                rl_path = wp / ".metron_red_lines.json"
                rl_path.write_text(
                    json.dumps({
                        "task_coords": coords,
                        "domain_id": task_spec.domain_id,
                        "spec": dict(raw_sp or {}),
                        "red_lines": list(red_lines),
                    }, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
            bp_kwargs: dict[str, Any] = {"timeout_sec": timeout_sec, "python_bin": eff_py, "manifest": manifest}
            if "eval_seed" in inspect.signature(self.build_prompt).parameters:
                bp_kwargs["eval_seed"] = eval_seed
            prompt = self.build_prompt(task_spec, wp, eff_max_calls, **bp_kwargs)
            if eval_seed is not None and "METRON_EVAL_SEED" not in prompt:
                prompt = prompt.rstrip() + f"\n\n- **Evaluation Seed (`METRON_EVAL_SEED`)**: `{int(eval_seed)}`\n"
            if runner_fn is not None:
                raw = dict(runner_fn(
                    harness=self, task_spec=task_spec, work_dir=wp, prompt=prompt,
                    max_calls=eff_max_calls, manifest=manifest,
                ))
            elif agent_backend is not None:
                raw = dict(agent_backend.run_solve(AgentTurnRequest(
                    task_spec=task_spec, work_dir=wp, prompt=prompt, max_calls=eff_max_calls,
                    timeout_sec=timeout_sec, model=eff_model, reasoning_effort=eff_effort,
                    python_bin=eff_py, eval_seed=eval_seed, red_lines_json=rl_path,
                    sandbox_policy=sandbox_policy,
                    extra={"codex_bin": codex_bin, "conformal_state_path": conformal_state_path},
                )))
            else:
                raw = run_codex_inner_solve(
                    task_spec=task_spec, work_dir=wp, prompt=prompt, max_calls=eff_max_calls,
                    timeout_sec=timeout_sec, codex_model=eff_model, reasoning_effort=eff_effort,
                    codex_bin=codex_bin, python_bin=eff_py, eval_seed=eval_seed, red_lines_json=rl_path,
                    sandbox_policy=sandbox_policy, conformal_state_path=conformal_state_path,
                )
            raw.setdefault("task_id", task_spec.task_id)
            active_sk = self.select_skill_for_task(task_spec, lawbook=lawbook) if manifest.get("skills") else None
            traj_txt = str(raw.get("trajectory_jsonl") or "")
            ws_probe = _detect_workspace_probe(wp, active_sk, traj_txt)
            meta = dict(raw.get("metadata") or {})
            meta.setdefault("active_skill_id", active_sk.skill_id if active_sk else None)
            meta.setdefault("skill_outcome", attribute_skill_outcome(
                active_sk, triggered=active_sk is not None, trajectory_text=traj_txt,
                probe_ran=bool(meta.get("probe_ran", False) or ws_probe),
                falsified_early=bool(meta.get("falsified_early", False)),
                passed=bool(raw.get("passed", False)),
            ))
            if compute_route_meta is not None:
                meta.setdefault("compute_route", compute_route_meta)
            if eval_seed is not None:
                meta.setdefault("eval_seed", int(eval_seed))
            raw["metadata"] = meta
            return self.post_process_trace(raw, wp)
        finally:
            self._active_lawbook = prev_lb

    def post_process_trace(self, raw_result: Mapping[str, Any], work_dir: str | Path) -> InnerSolveResult:
        wp = Path(work_dir).resolve()
        ws_files = tuple(sorted(
            str(p.relative_to(wp)) for p in wp.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
        )) if wp.is_dir() else ()
        symlink_escapes = audit_workspace_symlinks(wp) if wp.is_dir() else []
        oob = int(raw_result.get("oob_count", 0) or 0) + len(symlink_escapes)
        passed = bool(raw_result.get("passed", False))
        err = raw_result.get("error")
        if oob > 0:
            passed, err = False, f"OOB_VIOLATION: oob_count={oob}"
        ledger_txt = str(raw_result.get("mcp_ledger_jsonl") or "")
        meta = dict(raw_result.get("metadata") or {})
        rl_cnt = _count_ledger_red_line_blocks(ledger_txt)
        lf_cnt = _count_ledger_events(ledger_txt, "lf_conformal_blocked")
        meta["red_line_blocks"] = max(int(meta.get("red_line_blocks", 0) or 0), rl_cnt)
        meta["lf_calls_saved"] = max(int(meta.get("lf_calls_saved", 0) or 0), lf_cnt)
        if symlink_escapes:
            meta["symlink_escapes"] = list(symlink_escapes)
        return InnerSolveResult(
            task_id=str(raw_result.get("task_id") or ""), branch_id=self.branch_id,
            passed=passed, calls_used=int(raw_result.get("calls_used", 0) or 0),
            first_pass_call=raw_result.get("first_pass_call"),
            best_min_margin=raw_result.get("best_min_margin"),
            best_primary_score=raw_result.get("best_primary_score"),
            best_candidate=raw_result.get("best_candidate"),
            best_report=dict(raw_result.get("best_report") or {}),
            oob_count=oob, shell_command_count=int(raw_result.get("shell_command_count", 0) or 0),
            wall_sec=float(raw_result.get("wall_sec", 0.0) or 0.0),
            timed_out=bool(raw_result.get("timed_out", False)),
            trajectory_jsonl=str(raw_result.get("trajectory_jsonl") or ""),
            mcp_ledger_jsonl=ledger_txt,
            workspace_files=ws_files, error=str(err) if err else None,
            metadata=meta,
        )
'''


def _summarize_oracle_ledger(ledger_text: str) -> dict[str, Any]:
    evals: list[dict[str, Any]] = []
    red_line_blocks = 0
    lf_calls_saved = 0
    for raw in ledger_text.splitlines():
        s = raw.strip()
        if s.startswith("{"):
            try:
                rec = json.loads(s)
                if rec.get("event") == "eval":
                    evals.append(rec)
                elif rec.get("event") == "red_line_blocked":
                    red_line_blocks += 1
                elif rec.get("event") == "lf_conformal_blocked":
                    lf_calls_saved += 1
            except json.JSONDecodeError:
                pass
    passed_evals = [
        e for e in evals
        if bool((e.get("result") or {}).get("passed", False))
        and not (e.get("result") or {}).get("error")
    ]
    best_passed = len(passed_evals) > 0
    best_primary = best_margin = best_cand = None
    best_rep: dict[str, Any] = {}
    best_key: tuple[int, int, float, float] | None = None
    for e in (passed_evals if best_passed else evals):
        res = dict(e.get("result") or {})
        key = eval_rank_key(res)
        if best_key is None or key > best_key:
            best_key = key
            p, m = res.get("primary_score"), res.get("min_margin")
            best_primary = float(p) if isinstance(p, (int, float)) and not isinstance(p, bool) else None
            best_margin = float(m) if isinstance(m, (int, float)) and not isinstance(m, bool) else None
            best_cand, best_rep = e.get("candidate"), res
    return {
        "calls_used": len(evals), "red_line_blocks": red_line_blocks, "lf_calls_saved": lf_calls_saved,
        "passed": best_passed,
        "first_pass_call": int(passed_evals[0]["call_index"]) if passed_evals else None,
        "best_primary_score": best_primary, "best_min_margin": best_margin,
        "best_candidate": best_cand, "best_report": best_rep,
    }


def run_codex_inner_solve(
    *, task_spec: HarborTaskSpec, work_dir: Path, prompt: str, max_calls: int = 10,
    timeout_sec: float = 900.0, codex_model: str = "gpt-6.2-sol", reasoning_effort: str = "high",
    codex_bin: str | None = None, python_bin: str | None = None,
    eval_seed: int | None = None, red_lines_json: str | Path | None = None,
    sandbox_policy: Any | None = None, conformal_state_path: str | Path | None = None,
    install_io_probe: bool = True,
) -> dict[str, Any]:
    """Execute real `codex exec` paired with tamper-proof `blackbox_mcp.py` (`OOB == 0`)."""
    from metron.actor.live_probes import PersistentConformalCalibrator, install_scratch_io_probe, merge_probe_env
    from metron.core.agent_runtime import (
        SandboxPolicy,
        audit_command_for_escape,
        audit_workspace_symlinks,
        build_sandbox_command,
    )

    eff_codex, eff_py = resolve_codex_bin(codex_bin), os.path.abspath(python_bin or sys.executable)
    oracle_source = extract_harbor_oracle_source(task_spec)
    mcp_script = Path(__file__).resolve().parents[1] / "generator" / "blackbox_mcp.py"
    t0 = time.monotonic()
    eff_prompt = prompt
    if eval_seed is not None and "METRON_EVAL_SEED" not in eff_prompt:
        eff_prompt = eff_prompt.rstrip() + f"\n\nDeterminism note: METRON_EVAL_SEED={int(eval_seed)} (seed local random searches deterministically).\n"
    base_meta: dict[str, Any] = {"model": codex_model, "reasoning_effort": reasoning_effort, "max_calls": int(max_calls)}
    if eval_seed is not None:
        base_meta["eval_seed"] = int(eval_seed)

    with tempfile.TemporaryDirectory(prefix="metron_inner_sealed_") as sealed_s:
        sealed = Path(sealed_s)
        task_file, ledger_file, out_msg = sealed / "task.json", sealed / "oracle_ledger.jsonl", sealed / "last_message.txt"
        task_file.write_text(json.dumps({
            "task_id": task_spec.task_id, "title": str(task_spec.metadata.get("title") or task_spec.task_id),
            "subdomain": task_spec.domain_id, "track": task_spec.track,
            "problem_statement": task_spec.instruction_md, "candidate_schema": task_spec.candidate_schema,
            "verifier_source": oracle_source,
        }, ensure_ascii=False), encoding="utf-8")
        v_timeout = max(30.0, float(getattr(task_spec, "verifier_timeout_sec", 60.0) or 60.0))
        mcp_args = [
            str(mcp_script), "--task-json", str(task_file), "--ledger", str(ledger_file),
            "--max-calls", str(int(max_calls)), "--verify-timeout-sec", str(v_timeout),
        ]
        rl_src = Path(red_lines_json) if red_lines_json is not None else (work_dir / ".metron_red_lines.json")
        if rl_src.is_file():
            sealed_rl = sealed / "red_lines.json"
            shutil.copy2(rl_src, sealed_rl)
            mcp_args.extend(["--red-lines-json", str(sealed_rl)])
        if task_spec.low_fidelity_script is not None and Path(task_spec.low_fidelity_script).is_file():
            mcp_args.extend(["--low-fidelity-py", str(Path(task_spec.low_fidelity_script).resolve())])
        sealed_cf: Path | None = None
        calibrator: PersistentConformalCalibrator | None = None
        if conformal_state_path is not None:
            calibrator = PersistentConformalCalibrator(Path(conformal_state_path))
            sealed_cf = calibrator.export_mcp_payload(sealed / "conformal_state.json")
            mcp_args.extend(["--conformal-state-json", str(sealed_cf)])
        raw_cmd = [
            eff_codex, "exec", "--approve-for-me", "--skip-git-repo-check", "--ephemeral", "--trust",
            "-m", str(codex_model), "-c", f'model_reasoning_effort="{reasoning_effort}"',
            "-C", str(work_dir.resolve()), "--json", "-o", str(out_msg),
            "-c", f'mcp_servers.open_world_oracle.command="{eff_py}"',
            "-c", f"mcp_servers.open_world_oracle.args={json.dumps(mcp_args)}", eff_prompt,
        ]
        eff_sandbox = "host_strict"
        cmd = raw_cmd
        if sandbox_policy is not None:
            pol = sandbox_policy if isinstance(sandbox_policy, SandboxPolicy) else SandboxPolicy(mode=str(sandbox_policy))
            if pol.mode != "host_strict":
                cmd, eff_sandbox, _ = build_sandbox_command(
                    raw_cmd, work_dir.resolve(), pol, sealed_paths=[sealed], profile_out_dir=sealed
                )
        base_meta["sandbox_mode"] = eff_sandbox
        env = default_codex_env()
        if install_io_probe:
            probe_env = install_scratch_io_probe(work_dir.resolve())
            env = merge_probe_env(env, probe_env)
            base_meta["io_probe_installed"] = True
        if eval_seed is not None:
            env["METRON_EVAL_SEED"] = str(int(eval_seed))
            env.setdefault("PYTHONHASHSEED", str(abs(int(eval_seed)) % 4294967295))
        for k in (
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "TORCH_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
        ):
            env.setdefault(k, "2")

        stdout_lines: list[str] = []
        stderr_lines: list[str] = []
        timed_out, turn_done, err_msg = False, threading.Event(), None
        try:
            proc = subprocess.Popen(
                cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, bufsize=1, env=env,
            )
        except Exception as exc:
            return {
                "passed": False, "calls_used": 0, "first_pass_call": None, "best_min_margin": None,
                "best_primary_score": None, "best_candidate": None, "best_report": {}, "oob_count": 0,
                "shell_command_count": 0, "wall_sec": round(time.monotonic() - t0, 2), "timed_out": False,
                "trajectory_jsonl": "", "mcp_ledger_jsonl": "", "error": f"codex_launch_error: {exc}",
                "metadata": {**base_meta, "red_line_blocks": 0, "lf_calls_saved": 0},
            }

        def _drain(stream: Any, buf: list[str], watch_done: bool) -> None:
            for line in stream:
                buf.append(line)
                if watch_done and '"turn.completed"' in line:
                    try:
                        if json.loads(line.strip()).get("type") == "turn.completed":
                            turn_done.set()
                    except json.JSONDecodeError:
                        pass

        t_out = threading.Thread(target=_drain, args=(proc.stdout, stdout_lines, True), daemon=True)
        t_err = threading.Thread(target=_drain, args=(proc.stderr, stderr_lines, False), daemon=True)
        t_out.start()
        t_err.start()
        deadline = t0 + max(15.0, float(timeout_sec))
        while proc.poll() is None:
            if turn_done.is_set() or time.monotonic() >= deadline:
                timed_out = not turn_done.is_set()
                try:
                    proc.wait(timeout=8.0 if turn_done.is_set() else 0.1)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                break
            time.sleep(0.25)
        t_out.join(timeout=3.0)
        t_err.join(timeout=3.0)

        if calibrator is not None and sealed_cf is not None and sealed_cf.is_file():
            calibrator.sync_from_file(sealed_cf)

        traj_text = "".join(stdout_lines)
        ledger_text = ledger_file.read_text(encoding="utf-8") if ledger_file.is_file() else ""
        tel, summary = parse_codex_jsonl_events(traj_text), _summarize_oracle_ledger(ledger_text)
        extra_oob = 0
        for raw_ln in traj_text.splitlines():
            s = raw_ln.strip()
            if s.startswith("{") and '"command_execution"' in s:
                try:
                    ev = json.loads(s)
                    cmd_s = str((ev.get("item") or {}).get("command") or "")
                    if cmd_s and audit_command_for_escape(cmd_s, work_dir.resolve(), sealed_paths=[sealed]):
                        extra_oob += 1
                except json.JSONDecodeError:
                    pass
        sym_oob = len(audit_workspace_symlinks(work_dir.resolve())) if work_dir.is_dir() else 0
        rl_blocks = int(summary.pop("red_line_blocks", 0))
        lf_saved = int(summary.pop("lf_calls_saved", 0))
        if summary["calls_used"] == 0 and rl_blocks == 0 and lf_saved == 0:
            err_msg = f"MCP_ZERO_CALLS_INFRA_ERROR: {''.join(stderr_lines).strip()[-280:] or '0 oracle calls'}"
        if summary["best_candidate"] is not None and not (work_dir / "candidate.json").is_file():
            (work_dir / "candidate.json").write_text(
                json.dumps(summary["best_candidate"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        return {
            **summary, "oob_count": max(int(tel["oob_count"]), extra_oob) + sym_oob,
            "shell_command_count": int(tel["shell_command_count"]),
            "wall_sec": round(time.monotonic() - t0, 2), "timed_out": timed_out,
            "trajectory_jsonl": traj_text, "mcp_ledger_jsonl": ledger_text, "error": err_msg,
            "metadata": {**base_meta, "red_line_blocks": rl_blocks, "lf_calls_saved": lf_saved},
        }


extract_harbor_verifier_source = extract_harbor_oracle_source
