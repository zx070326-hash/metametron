"""ContinualSkillBench Local Deterministic Adapter & 4-Arm Controlled Experiment Harness.

Provides:
  1. 100% Docker-free, API-key-free task loader & deterministic local grading for
     ContinualSkillBench (arXiv:2608.03874) wired directly onto `src/metron/outer/`:
     - Exact Pilot-24 slice (Finance-12 + Math-12) AND arbitrary domain/limit/full offline
       deterministic slices (268/500 paper tasks + 80 bonus science-100 tasks).
     - Strict forward-only acyclic dependency graphs (`u < v`) compatible with
       `OuterHarnessEngine` (`_toposort_tasks`).
     - Dual scoring on `math-100`: `sympy_canonical` (primary, using proper
       `sympy.parsing.sympy_parser.parse_expr` + `\\pm` root-set equivalence + documented
       repair of upstream truncated MathCode T065/T066/T067 specs) AND
       `upstream_inline_parity` (exact verbatim `sequential_subtask_judge.py` /
       unmodified upstream spec parity).
     - Zero answer leakage into `agent_work` (ground-truth answers live only in a
       private `CSBSpecStore`, never inside `OuterTask.metadata` or workspace files).
  2. Live 4-Arm Controlled Experiment on `gpt-6.2-sol` (running all 4 arms in parallel,
     24 tasks strictly sequentially in dependency order inside each arm, crash-safe
     per-task JSONL checkpointing, and 6-anchor empirical FGT/BWT/FWT/CPG replay):
     - Arm 1 (`cold_start`): Fresh workspace, empty `H_0`, zero memory/skills/code lib.
     - Arm 2 (`icl_recent_feedback`): Direct ICL sliding window (`K=4`) of recent
       completed task outcomes & verifier diagnostics.
     - Arm 3 (`text_only_skill_lib`): Upstream `codex-seq`-style unbounded Markdown
       `skills/*.md` updated by `gpt-6.2-sol` after each task (no code sinking, no
       `always.md` cap, no pruning, no `RegressionBudget` gate).
     - Arm 4 (`metron_outer_harness`): True Metron v0.5 Two-Substrate Outer-Harness
       powered by `src/metron/outer/` (`HarnessBundle`, `GenericStreamTaskEnv`,
       `OuterHarnessEngine`, `diagnose`, `metabolism`, `RegressionBudget(FGT=0)`,
       `CallableMetaProposer` backed by `gpt-6.2-sol`, `export_sdpo_record`, read-only
       `metron_lib/` mounting, and full solver + Meta-Evolver token accounting).
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import json
import math
import os
import re
import shutil
import stat
import string
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from metron.outer.bundle import (
    ALL_MUTATION_AXES,
    DEFAULT_MAX_ALWAYS_CHARS,
    HarnessBundle,
    HarnessMutation,
    apply_mutation,
    create_empty_bundle,
)
from metron.outer.diagnose import BottleneckDiagnosis, diagnose, export_sdpo_record
from metron.outer.engine import (
    CallableMetaProposer,
    OuterHarnessEngine,
    _toposort_tasks,
)
from metron.outer.metabolism import (
    find_promotion_or_sink_candidates,
    propose_prune_mutation,
)
from metron.outer.metrics import (
    LongHorizonMetrics,
    RegressionBudget,
    check_regression_gate,
    compute_long_horizon_metrics,
    cost_units,
)
from metron.outer.protocol import (
    EpisodeCost,
    EpisodeOutcome,
    GenericStreamTaskEnv,
    OuterTask,
)

REPO_ROOT = Path("/Users/alienation/Desktop/meta")
PYTHON_BIN = REPO_ROOT / ".venv" / "bin" / "python"
CODEX_BIN = Path("/Users/alienation/.local/bin/codex")
CSB_ROOT = REPO_ROOT / "external_refs" / "ContinualSkillBench" / "Continual-Skill-Bench"
DEFAULT_OUT_ROOT = REPO_ROOT / "runs" / "continual_skill_bench"
DEFAULT_TMP_ROOT = Path("/tmp/metron-csb")

DEFAULT_MODEL = "gpt-6.2-sol"
DEFAULT_PROFILE = "codex1"
DEFAULT_REASONING_EFFORT = "medium"

DOMAIN_CONFIG: dict[str, dict[str, str | None]] = {
    "finance": {
        "folder": "finance-econ-100",
        "ordered_jsonl": "scripts/finance/finance_tasks_ordered.jsonl",
    },
    "math": {
        "folder": "math-100",
        "ordered_jsonl": "scripts/mathematics/math_tasks_ordered.jsonl",
    },
    "office": {
        "folder": "office-100",
        "ordered_jsonl": "scripts/office/office_tasks_ordered.jsonl",
    },
    "law": {
        "folder": "law-100",
        "ordered_jsonl": "scripts/law/law_tasks_ordered.jsonl",
    },
    "healthcare": {
        "folder": "healthcare-100",
        "ordered_jsonl": "scripts/healthcare/healthcare_tasks_ordered.jsonl",
    },
    "science": {
        "folder": "science-100",
        "ordered_jsonl": None,
    },
}

PAPER_DOMAINS: tuple[str, ...] = ("finance", "math", "office", "law", "healthcare")

# Exact Pilot-24 from docs/CONTINUAL_SKILL_BENCH_PLAN.md Section 7.1
PILOT24_FINANCE_IDS: tuple[int, ...] = (1, 2, 3, 5, 7, 25, 30, 35, 43, 63, 80, 81)
PILOT24_MATH_IDS: tuple[int, ...] = (1, 2, 9, 10, 19, 28, 29, 40, 41, 64, 65, 68)
PILOT24_ANCHOR_IDS: tuple[str, ...] = (
    "finance_t001",
    "finance_t002",
    "finance_t003",
    "math_t001",
    "math_t002",
    "math_t009",
)

# Upstream ContinualSkillBench math-100/environment/tasks_spec.json has 3 truncated MathCode
# answers caused by a non-nested \boxed{...} regex during upstream dataset export:
#   T065: Simplify 1/330 + 19/30 = 210/330 = 7/11         (raw spec: "\\frac{7")
#   T066: Simplify 10a^3 / (55a^2) at a=3 = 6/11          (raw spec: "\\frac{6")
#   T067: Solve 12^3 = (9^2 / 3) * 2^{12p} -> p = 1/2     (raw spec: "p = \\frac{1")
# Used ONLY in `sympy_canonical` mode; `upstream_inline_parity` ALWAYS uses raw unmodified spec!
MATHCODE_TRUNCATED_ANSWER_REPAIRS: dict[int, str] = {
    65: r"\frac{7}{11}",
    66: r"\frac{6}{11}",
    67: r"\frac{1}{2}",
}

INVESTORBENCH_FINANCE_IDS: frozenset[int] = frozenset({2, 30, 32, 34, 43, 66})
INVESTORBENCH_TICKER_MAP: dict[int, str] = {
    2: "hon",
    30: "btc",
    32: "uvv",
    34: "jnj",
    43: "msft",
    66: "nflx",
}

ALL_ARMS: tuple[str, ...] = (
    "cold_start",
    "icl_recent_feedback",
    "text_only_skill_lib",
    "metron_outer_harness",
)

FORBIDDEN_WORKSPACE_FILENAMES: frozenset[str] = frozenset(
    {
        "tasks_spec.json",
        "instruction.md",
        "test_outputs.py",
        "qa_eval.py",
        "clawbench_eval.py",
        "investorbench_eval.py",
        "mathcode_eval.py",
        "math_equiv.py",
        "aggregate_reward.py",
    }
)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Task Spec Store & Acyclic ContinualSkillBench Loader (Zero Answer Leakage)
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class CSBSpecRecord:
    """Private ground-truth specification held outside OuterTask & agent_work."""

    outer_task_id: str
    domain: str
    folder: str
    csb_task_id: int
    source: str
    source_id: str
    eval_type: str
    answer: str
    numeric_tolerance: float
    f1_threshold: float
    answer_grader: str | None
    data_dir: Path | None
    tests_dir: Path
    setup_claw_sh: Path | None


@dataclass(frozen=True)
class GradeResult:
    """Deterministic grading verdict with dual scoring on math-100."""

    passed: bool
    primary_score: float
    upstream_inline_parity: float
    faults: tuple[str, ...]
    privileged_feedback: dict[str, Any]
    secondary_metrics: dict[str, float]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _difficulty_to_int(raw_diff: Any, skill_layer: Any = None) -> int:
    if isinstance(raw_diff, int):
        return max(1, min(4, raw_diff))
    s = str(raw_diff or "").strip().lower()
    mapping = {"easy": 1, "medium": 2, "hard": 3, "competition": 4, "expert": 4}
    if s in mapping:
        return mapping[s]
    if skill_layer is not None:
        try:
            return max(1, min(4, int(skill_layer)))
        except (TypeError, ValueError):
            pass
    return 2


def rewrite_instruction_paths(text: str) -> str:
    """Rewrite container paths (/app, /root/data, environment/data) to relative workdir paths."""
    out = text
    out = out.replace("/app/workspace/", "workspace/")
    out = out.replace("/app/workspace", "workspace")
    out = out.replace("/app/task_", "task_")
    out = out.replace("/app/", "./")
    out = out.replace("/root/data/", "data/")
    out = out.replace("/root/data", "data")
    out = out.replace("environment/data/", "data/")
    out = out.replace("environment/data", "data")
    return out


def _load_instruction_blocks(task_folder: Path) -> list[str]:
    inst_md = task_folder / "instruction.md"
    if not inst_md.is_file():
        return []
    raw = inst_md.read_text(encoding="utf-8")
    return [b.strip() for b in raw.split("---TASK_BREAK---") if b.strip()]


def _extract_dependencies(
    domain: str,
    specs_by_id: dict[int, dict[str, Any]],
    selected_ids: list[int],
    ordered_jsonl_path: Path | None,
) -> dict[int, tuple[str, ...]]:
    """Build strictly acyclic forward-only dependency lists (`u < v`) for selected tasks."""
    selected_set = set(selected_ids)
    deps_num: dict[int, set[int]] = {tid: set() for tid in selected_ids}

    if domain == "math":
        # Layered prerequisite tags matched via source_id + skill_layer fallback
        ord_by_sid: dict[str, dict[str, Any]] = {}
        if ordered_jsonl_path and ordered_jsonl_path.is_file():
            for line in ordered_jsonl_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                sid = row.get("source_id")
                if sid:
                    ord_by_sid[str(sid)] = row

        sorted_sel = sorted(selected_ids)
        for tid in sorted_sel:
            spec = specs_by_id[tid]
            layer = int(spec.get("skill_layer") or 1)
            row = ord_by_sid.get(str(spec.get("source_id") or ""))
            prereq_tags = set(row.get("prerequisite_tags") or []) if row else set()
            matched_prev: list[int] = []
            if prereq_tags:
                for prev_tid in sorted_sel:
                    if prev_tid >= tid:
                        break
                    prev_tags = set(specs_by_id[prev_tid].get("skill_tags") or [])
                    if prev_tags & prereq_tags:
                        matched_prev.append(prev_tid)
            if not matched_prev and layer > 1:
                lower = [
                    p
                    for p in sorted_sel
                    if p < tid and int(specs_by_id[p].get("skill_layer") or 1) < layer
                ]
                if lower:
                    matched_prev = [lower[-1]]
            # Keep strictly forward u < v, capping fan-in to direct prerequisites
            for prev_tid in matched_prev[-2:]:
                if prev_tid < tid:
                    deps_num[tid].add(prev_tid)
    elif ordered_jsonl_path and ordered_jsonl_path.is_file():
        rows = [
            json.loads(line)
            for line in ordered_jsonl_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        pre_to_order: dict[str, int] = {}
        for row in rows:
            pre_id = row.get("task_id")
            ord_id = row.get("order")
            if pre_id is not None and ord_id is not None:
                pre_to_order[f"task_{pre_id}"] = int(ord_id)
                pre_to_order[str(pre_id)] = int(ord_id)

        for row in rows:
            u = row.get("order")
            if u is None:
                continue
            u_int = int(u)
            if u_int not in selected_set:
                continue
            for dst in row.get("skill_transfer_out") or []:
                v_int = pre_to_order.get(str(dst))
                # Critical adapter invariant: retain STRICTLY forward edges u < v
                if v_int is not None and u_int < v_int and v_int in selected_set:
                    deps_num[v_int].add(u_int)

    return {
        tid: tuple(f"{domain}_t{u:03d}" for u in sorted(us))
        for tid, us in deps_num.items()
    }


def load_domain_tasks(
    domain: str,
    *,
    task_ids: Sequence[int] | None = None,
    deterministic_only: bool = True,
    offline_only: bool = True,
    limit: int | None = None,
    csb_root: Path = CSB_ROOT,
) -> tuple[list[OuterTask], dict[str, CSBSpecRecord]]:
    """Load ContinualSkillBench tasks as OuterTasks + private CSBSpecRecord store."""
    if domain not in DOMAIN_CONFIG:
        raise ValueError(f"Unknown domain {domain!r}; choose from {sorted(DOMAIN_CONFIG)}")

    cfg = DOMAIN_CONFIG[domain]
    folder = str(cfg["folder"])
    task_folder = csb_root / "tasks" / folder
    spec_path = task_folder / "environment" / "tasks_spec.json"
    if not spec_path.is_file():
        raise FileNotFoundError(f"Missing tasks_spec.json at {spec_path}")

    raw_specs: list[dict[str, Any]] = json.loads(spec_path.read_text(encoding="utf-8"))
    specs_by_id = {int(s["task_id"]): s for s in raw_specs}
    md_blocks = _load_instruction_blocks(task_folder)

    if task_ids is not None:
        selected_ids = [int(t) for t in task_ids]
        for tid in selected_ids:
            if tid not in specs_by_id:
                raise ValueError(f"task_id {tid} not found in {domain} ({spec_path})")
    else:
        selected_ids = []
        for s in raw_specs:
            et = str(s.get("eval_type") or "")
            src = str(s.get("source") or "").strip().lower()
            if deterministic_only and et == "rubric_judge":
                continue
            if offline_only and src == "gaia":
                continue
            selected_ids.append(int(s["task_id"]))
        if limit is not None:
            selected_ids = selected_ids[: int(limit)]

    ordered_rel = cfg.get("ordered_jsonl")
    ordered_path = (csb_root / ordered_rel) if ordered_rel else None
    deps_map = _extract_dependencies(domain, specs_by_id, selected_ids, ordered_path)

    data_dir = task_folder / "environment" / "data"
    if not data_dir.is_dir():
        data_dir = None
    tests_dir = task_folder / "tests"
    setup_claw_sh = task_folder / "environment" / "setup_claw.sh"
    if not setup_claw_sh.is_file():
        alt_setup = tests_dir / "setup_claw.sh"
        setup_claw_sh = alt_setup if alt_setup.is_file() else None

    tasks: list[OuterTask] = []
    spec_store: dict[str, CSBSpecRecord] = {}

    for tid in selected_ids:
        s = specs_by_id[tid]
        outer_id = f"{domain}_t{tid:03d}"
        eval_type = str(s.get("eval_type") or "")
        source = str(s.get("source") or "")
        source_id = str(s.get("source_id") or "")

        if 1 <= tid <= len(md_blocks):
            raw_prompt = md_blocks[tid - 1]
        else:
            raw_prompt = str(s.get("instruction") or "")
        prompt = rewrite_instruction_paths(raw_prompt)

        is_investorbench = domain == "finance" and (
            source.lower() == "investorbench" or tid in INVESTORBENCH_FINANCE_IDS
        )
        is_mathcode = domain == "math" and (
            source.lower() == "mathcode" or eval_type == "programmatic"
        )
        is_clawbench = eval_type == "programmatic" and not is_investorbench and not is_mathcode

        skill_tags = [str(t) for t in (s.get("skill_tags") or [])]
        keywords = list(
            dict.fromkeys(
                [
                    domain,
                    eval_type,
                    source.lower(),
                    *skill_tags,
                    *(
                        ["investorbench", INVESTORBENCH_TICKER_MAP.get(tid, "")]
                        if is_investorbench
                        else []
                    ),
                    *(["clawbench"] if is_clawbench else []),
                    *(["mathcode", "python", "sympy"] if is_mathcode else []),
                ]
            )
        )
        keywords = [k for k in keywords if k]

        # Strictly ZERO ground-truth answers in OuterTask.metadata!
        task = OuterTask(
            task_id=outer_id,
            domain=domain,
            prompt=prompt,
            difficulty=_difficulty_to_int(s.get("difficulty"), s.get("skill_layer")),
            dependencies=deps_map.get(tid, ()),
            metadata={
                "csb_task_id": tid,
                "folder": folder,
                "source": source,
                "source_id": source_id,
                "eval_type": eval_type,
                "difficulty_label": str(s.get("difficulty") or ""),
                "skill_layer": s.get("skill_layer"),
                "skill_tags": skill_tags,
                "keywords": keywords,
                "output_filename": f"task_{tid:03d}_output.json",
                "is_investorbench": is_investorbench,
                "is_mathcode": is_mathcode,
                "is_clawbench": is_clawbench,
                "higher_is_better": True,
            },
        )
        tasks.append(task)

        spec_store[outer_id] = CSBSpecRecord(
            outer_task_id=outer_id,
            domain=domain,
            folder=folder,
            csb_task_id=tid,
            source=source,
            source_id=source_id,
            eval_type=eval_type,
            answer=str(s.get("answer") if s.get("answer") is not None else ""),
            numeric_tolerance=float(s.get("numeric_tolerance") or 1e-4),
            f1_threshold=float(s.get("f1_threshold") or 0.5),
            answer_grader=(str(s["answer_grader"]) if s.get("answer_grader") else None),
            data_dir=data_dir,
            tests_dir=tests_dir,
            setup_claw_sh=setup_claw_sh,
        )

    # Guarantee acyclicity immediately on load
    ordered = _toposort_tasks(tasks)
    return ordered, spec_store


def load_pilot24(csb_root: Path = CSB_ROOT) -> tuple[list[OuterTask], dict[str, CSBSpecRecord]]:
    """Load exact Pilot-24: Finance-12 followed by Math-12 in strict dependency order."""
    fin_tasks, fin_specs = load_domain_tasks(
        "finance", task_ids=PILOT24_FINANCE_IDS, csb_root=csb_root
    )
    math_tasks, math_specs = load_domain_tasks(
        "math", task_ids=PILOT24_MATH_IDS, csb_root=csb_root
    )
    combined_tasks = _toposort_tasks([*fin_tasks, *math_tasks])
    combined_specs = {**fin_specs, **math_specs}
    return combined_tasks, combined_specs


def load_offline_deterministic_slice(
    *,
    domains: Sequence[str] = PAPER_DOMAINS,
    include_science: bool = False,
    limit_per_domain: int | None = None,
    csb_root: Path = CSB_ROOT,
) -> tuple[list[OuterTask], dict[str, CSBSpecRecord]]:
    """Load full offline deterministic CSB slice (268/500 paper tasks + optional 80 science)."""
    doms = list(domains)
    if include_science and "science" not in doms:
        doms.append("science")
    all_tasks: list[OuterTask] = []
    all_specs: dict[str, CSBSpecRecord] = {}
    for d in doms:
        t_list, s_map = load_domain_tasks(
            d,
            deterministic_only=True,
            offline_only=True,
            limit=limit_per_domain,
            csb_root=csb_root,
        )
        all_tasks.extend(t_list)
        all_specs.update(s_map)
    return _toposort_tasks(all_tasks), all_specs


# ─────────────────────────────────────────────────────────────────────────────
# 2. Clean Workspace Provisioning & Zero-Leakage Audit
# ─────────────────────────────────────────────────────────────────────────────


def prepare_agent_workspace(
    task: OuterTask,
    spec: CSBSpecRecord,
    workdir: Path,
    *,
    bundle_lib_dir: Path | None = None,
    prose_skills_dir: Path | None = None,
) -> Path:
    """Create a fresh isolated agent_work directory with ONLY allowed input data files."""
    ws_root = Path(workdir).resolve()
    if ws_root.exists():
        shutil.rmtree(ws_root)
    ws_root.mkdir(parents=True, exist_ok=True)
    (ws_root / "workspace").mkdir(parents=True, exist_ok=True)

    # 1. Copy ONLY allowed input data files (never tasks_spec.json, tests/, or instruction.md)
    if spec.data_dir is not None and spec.data_dir.is_dir():
        dst_data = ws_root / "data"
        dst_data.mkdir(parents=True, exist_ok=True)
        if task.metadata.get("is_investorbench"):
            ticker = INVESTORBENCH_TICKER_MAP.get(spec.csb_task_id)
            if ticker:
                src_file = spec.data_dir / f"{ticker}.json"
                if src_file.is_file():
                    shutil.copy2(src_file, dst_data / src_file.name)
        elif task.metadata.get("is_clawbench") or spec.domain in ("office", "law", "healthcare", "science"):
            for item in spec.data_dir.iterdir():
                if item.name in FORBIDDEN_WORKSPACE_FILENAMES:
                    continue
                target = dst_data / item.name
                if item.is_dir():
                    shutil.copytree(item, target)
                elif item.is_file():
                    shutil.copy2(item, target)
            # Office claw-bench expects fixtures inside workspace/ directly when no setup_claw.sh exists
            if task.metadata.get("is_clawbench") and spec.setup_claw_sh is None:
                for item in dst_data.iterdir():
                    target = ws_root / "workspace" / item.name
                    if item.is_dir():
                        shutil.copytree(item, target, dirs_exist_ok=True)
                    elif item.is_file():
                        shutil.copy2(item, target)

    # 2. Run setup_claw.sh for ClawBench tasks that require deterministic workspace generation
    if task.metadata.get("is_clawbench") and spec.setup_claw_sh is not None:
        env = dict(os.environ)
        env["PATH"] = f"{PYTHON_BIN.parent}:{env.get('PATH', '')}"
        proc = subprocess.run(
            ["bash", str(spec.setup_claw_sh), str(ws_root / "workspace")],
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"setup_claw.sh failed for {task.task_id}: {proc.stderr or proc.stdout}"
            )

    # 3. Mount Metron H_k code/lib/ READ-ONLY into agent_work/metron_lib/ (Arm 4 only)
    if bundle_lib_dir is not None and bundle_lib_dir.is_dir():
        py_files = sorted(
            p for p in bundle_lib_dir.glob("*.py") if p.is_file() and not p.name.startswith("_")
        )
        if py_files:
            mlib = ws_root / "metron_lib"
            mlib.mkdir(parents=True, exist_ok=True)
            init_file = mlib / "__init__.py"
            init_file.write_text("# Read-only Metron Outer-Harness code/lib snapshot.\n", encoding="utf-8")
            os.chmod(init_file, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            for pf in py_files:
                dst = mlib / pf.name
                shutil.copy2(pf, dst)
                os.chmod(dst, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

    # 4. Mount prose skills/ READ-ONLY into agent_work/skills/ (Arm 3 only)
    if prose_skills_dir is not None and prose_skills_dir.is_dir():
        md_files = sorted(p for p in prose_skills_dir.glob("*.md") if p.is_file())
        if md_files:
            sdir = ws_root / "skills"
            sdir.mkdir(parents=True, exist_ok=True)
            for mf in md_files:
                dst = sdir / mf.name
                shutil.copy2(mf, dst)
                os.chmod(dst, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

    return ws_root


def assert_no_answer_leakage(workdir: Path, task: OuterTask, spec: CSBSpecRecord) -> None:
    """Verify that neither OuterTask.metadata nor workdir leaks ground truth or verifier files."""
    if "answer" in task.metadata:
        raise AssertionError(f"Ground-truth 'answer' leaked into OuterTask.metadata for {task.task_id}")
    for p in Path(workdir).rglob("*"):
        if p.name in FORBIDDEN_WORKSPACE_FILENAMES:
            raise AssertionError(f"Forbidden verifier/spec file leaked into workspace: {p}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Deterministic Local Evaluators (Exact, Numeric, F1, MathCode, InvestorBench, ClawBench)
# ─────────────────────────────────────────────────────────────────────────────

_MC_RE = re.compile(r"^[A-Ea-e]$")
_FRAC_RE = re.compile(r"\\(?:d|t)?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}")
_SQRT_BRACE_RE = re.compile(r"\\sqrt\s*\{([^{}]+)\}")
_SQRT_DIGIT_RE = re.compile(r"\\sqrt(\d+)")
_TEXT_RE = re.compile(r"\\text\s*\{([^{}]+)\}")
_BOXED_RE = re.compile(r"\\boxed\s*\{(.+)\}\s*$")
_DOLLAR_RE = re.compile(r"^\$+|\$+$")


def _extract_qa_answer(data: Any) -> str:
    if not isinstance(data, dict):
        return ""
    for key in ("answer", "final_answer", "short_answer", "response", "submission", "solution"):
        val = data.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return ""


def _norm_upstream_inline(text: str) -> str:
    """Exact verbatim _norm from sequential_subtask_judge.py:292-296."""
    s = str(text).strip().lower()
    s = s.replace(",", " ").replace(".", " ")
    s = s.replace(";", " ").replace(":", " ")
    return " ".join(s.split())


def _parse_numeric_plain(text: str) -> float:
    s = str(text).strip()
    s = _DOLLAR_RE.sub("", s)
    s = s.replace(",", "").replace("$", "").replace("%", "").strip()
    return float(s)


def _normalize_f1(text: str) -> str:
    t = str(text).lower()
    t = re.sub(r"\b(a|an|the)\b", " ", t)
    t = t.translate(str.maketrans("", "", string.punctuation))
    return " ".join(t.split())


def token_f1(prediction: str, ground_truth: str) -> float:
    pred_tokens = _normalize_f1(prediction).split()
    gold_tokens = _normalize_f1(ground_truth).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(pred_tokens)
    rec = num_same / len(gold_tokens)
    return 2.0 * prec * rec / (prec + rec)


def _normalize_math_exact(text: str) -> str:
    s = str(text).strip().lower()
    s = _DOLLAR_RE.sub("", s)
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\cdot", "")
    s = s.translate(str.maketrans({"{": "(", "}": ")", "[": "(", "]": ")"}))
    s = s.replace(",", "").replace(".", "").replace(";", "").replace(":", "")
    return "".join(s.split())


def _strip_math_wrappers(text: str) -> str:
    s = str(text).strip()
    s = _DOLLAR_RE.sub("", s).strip()
    m = _BOXED_RE.search(s)
    if m:
        s = m.group(1).strip()
    if s.startswith("\\(") and s.endswith("\\)"):
        s = s[2:-2].strip()
    if s.startswith("\\[") and s.endswith("\\]"):
        s = s[2:-2].strip()
    return s


def _latex_to_sympy_str(text: str) -> str:
    s = _strip_math_wrappers(text)
    # Strip leading variable assignment like "p = ..." or "x = ..."
    s = re.sub(r"^[a-zA-Z]\s*=\s*", "", s)
    for _ in range(10):
        new = _FRAC_RE.sub(r"((\1)/(\2))", s)
        if new == s:
            break
        s = new
    s = _SQRT_BRACE_RE.sub(r"sqrt(\1)", s)
    s = _SQRT_DIGIT_RE.sub(r"sqrt(\1)", s)
    s = _TEXT_RE.sub(r"\1", s)
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = s.replace("\\pi", "pi")
    s = s.replace("{", "(").replace("}", ")")
    s = re.sub(r"\\left\s*", "", s)
    s = re.sub(r"\\right\s*", "", s)
    s = re.sub(r"\\([a-zA-Z]+)", r"\1", s)
    s = s.replace("^", "**")
    s = re.sub(r"\s+", "", s)
    return s


def _parse_sympy_expr(text: str) -> Any:
    """Parse mathematical expression using proper sympy.parsing.sympy_parser.parse_expr."""
    from sympy.parsing.sympy_parser import (
        convert_xor,
        implicit_multiplication_application,
        parse_expr,
        standard_transformations,
    )

    raw = _strip_math_wrappers(text)
    if not raw:
        raise ValueError("empty expression")
    transformations = standard_transformations + (
        implicit_multiplication_application,
        convert_xor,
    )
    candidates = [_latex_to_sympy_str(raw), raw]
    last_err: Exception | None = None
    for cand in candidates:
        cand = cand.strip()
        if not cand:
            continue
        try:
            return parse_expr(cand, transformations=transformations, evaluate=True)
        except Exception as exc:
            last_err = exc
    raise ValueError(str(last_err or "could not parse math expression"))


def _sympy_exprs_equal(e_expr: Any, a_expr: Any, tol: float = 1e-4) -> bool:
    import sympy

    try:
        diff = sympy.simplify(e_expr - a_expr)
        if diff == 0:
            return True
    except Exception:
        pass
    try:
        if e_expr.equals(a_expr):
            return True
    except Exception:
        pass
    try:
        ef = complex(e_expr.evalf())
        af = complex(a_expr.evalf())
        if abs(ef.imag) < 1e-9 and abs(af.imag) < 1e-9:
            return abs(ef.real - af.real) / max(abs(ef.real), 1e-12) <= tol
    except Exception:
        pass
    return False


def sympy_canonical_match(
    expected: str,
    actual: str,
    eval_type: str,
    *,
    numeric_tolerance: float = 1e-4,
) -> bool:
    """Canonical SymPy-aware equivalence fixing upstream math_equiv.py bugs."""
    exp_s = str(expected).strip()
    act_s = str(actual).strip()
    if not act_s:
        return False

    # 1. Single-letter multiple choice (AMC12)
    if _MC_RE.fullmatch(exp_s):
        cleaned = _strip_math_wrappers(act_s).strip("() .")
        return exp_s.upper() == cleaned.upper()

    # 2. Pure numeric comparison
    if eval_type == "numeric":
        try:
            e = _parse_numeric_plain(exp_s)
            a = _parse_numeric_plain(act_s)
            if abs(e - a) / max(abs(e), 1e-12) <= numeric_tolerance:
                return True
        except (ValueError, ZeroDivisionError):
            pass
        # Allow symbolic forms of numbers like "0", "55", "7/11", "sqrt(9)"
        try:
            return _sympy_exprs_equal(_parse_sympy_expr(exp_s), _parse_sympy_expr(act_s), numeric_tolerance)
        except Exception:
            return _normalize_math_exact(exp_s) == _normalize_math_exact(act_s)

    # 3. Exact / symbolic match
    if _normalize_math_exact(exp_s) == _normalize_math_exact(act_s):
        return True

    # 4. Handle \pm root pairs (e.g. expected "1 \pm \sqrt{2}" vs "1 - \sqrt{2} | 1 + \sqrt{2}")
    exp_stripped = _strip_math_wrappers(exp_s)
    act_stripped = _strip_math_wrappers(act_s)
    if r"\pm" in exp_stripped or "±" in exp_stripped:
        pm_norm_exp = exp_stripped.replace("±", r"\pm")
        parts = pm_norm_exp.split(r"\pm")
        if len(parts) == 2:
            lhs, rhs = parts[0].strip(), parts[1].strip()
            exp_pair = [f"({lhs})+({rhs})", f"({lhs})-({rhs})"]
            if r"\pm" in act_stripped or "±" in act_stripped:
                aparts = act_stripped.replace("±", r"\pm").split(r"\pm")
                if len(aparts) == 2:
                    act_pair = [f"({aparts[0].strip()})+({aparts[1].strip()})", f"({aparts[0].strip()})-({aparts[1].strip()})"]
                else:
                    act_pair = []
            else:
                act_pair = [p.strip() for p in re.split(r"\s*(?:\||,|and)\s*", act_stripped) if p.strip()]
            if len(act_pair) == 2:
                try:
                    e0, e1 = _parse_sympy_expr(exp_pair[0]), _parse_sympy_expr(exp_pair[1])
                    a0, a1 = _parse_sympy_expr(act_pair[0]), _parse_sympy_expr(act_pair[1])
                    if (
                        (_sympy_exprs_equal(e0, a0, numeric_tolerance) and _sympy_exprs_equal(e1, a1, numeric_tolerance))
                        or (_sympy_exprs_equal(e0, a1, numeric_tolerance) and _sympy_exprs_equal(e1, a0, numeric_tolerance))
                    ):
                        return True
                except Exception:
                    pass

    # 5. Numeric equivalence fallback
    try:
        e = _parse_numeric_plain(exp_s)
        a = _parse_numeric_plain(act_s)
        if abs(e - a) / max(abs(e), 1e-12) <= numeric_tolerance:
            return True
    except (ValueError, ZeroDivisionError):
        pass

    # 6. SymPy symbolic equivalence
    try:
        return _sympy_exprs_equal(_parse_sympy_expr(exp_s), _parse_sympy_expr(act_s), numeric_tolerance)
    except Exception:
        return False


def upstream_inline_qa_score(
    expected: str,
    actual: str,
    eval_type: str,
    *,
    numeric_tolerance: float = 1e-4,
) -> float:
    """Exact verbatim scoring parity with Harbor sequential_subtask_judge.py:292-313."""
    exp_s = str(expected).strip()
    act_s = str(actual).strip()
    if not act_s:
        return 0.0
    if eval_type == "exact_match":
        return 1.0 if _norm_upstream_inline(exp_s) == _norm_upstream_inline(act_s) else 0.0
    if eval_type == "f1":
        return round(token_f1(act_s, exp_s), 4)
    if eval_type == "numeric":
        try:
            e = _parse_numeric_plain(exp_s)
            a = _parse_numeric_plain(act_s)
            return 1.0 if abs(e - a) / max(abs(e), 1e-12) <= numeric_tolerance else 0.0
        except (ValueError, ZeroDivisionError):
            return 1.0 if _norm_upstream_inline(exp_s) == _norm_upstream_inline(act_s) else 0.0
    return 0.0


def _postprocess_mathcode(code: str) -> str:
    text = str(code)
    if "</code>" in text:
        text = text.split("</code>")[0]
    text = text.replace("```python", "").replace("```py", "")
    if "```" in text:
        text = text.split("```")[0]
    text = text.split("\nEND SOLUTION")[0]
    text = text.replace("<code>", "")
    return text.strip()


def _extract_mathcode(data: Any) -> str:
    if not isinstance(data, dict):
        return ""
    for key in ("code", "python_code", "python", "solution_code", "snippet"):
        val = data.get(key)
        if val is not None and str(val).strip():
            return _postprocess_mathcode(str(val))
    return ""


def _execute_mathcode(code: str, workdir: Path, *, timeout: int = 45) -> tuple[bool, str, str]:
    """Execute agent MathCode snippet in an isolated subprocess with numpy & sympy."""
    runner = textwrap.dedent(
        """
        import contextlib, io, json, math, sys, traceback
        import numpy as np
        import sympy

        code_path = sys.argv[1]
        extra_paths = json.loads(sys.argv[2])
        for p in extra_paths:
            if p and p not in sys.path:
                sys.path.insert(0, p)

        code = open(code_path, encoding="utf-8").read()
        stdout = io.StringIO()
        result = None
        err = None
        try:
            g = {
                "__name__": "__main__",
                "math": math,
                "np": np,
                "numpy": np,
                "sympy": sympy,
            }
            with contextlib.redirect_stdout(stdout):
                exec(compile(code, "<agent_code>", "exec"), g, g)
            for key in ("result", "answer", "final_answer", "res", "output"):
                if key in g and g[key] is not None:
                    result = g[key]
                    break
            if result is None:
                out = stdout.getvalue().strip()
                if out:
                    result = out.splitlines()[-1].strip()
        except Exception:
            err = traceback.format_exc()
        print(json.dumps({
            "ok": err is None,
            "result": None if result is None else str(result),
            "stdout": stdout.getvalue()[:2000],
            "error": err,
        }))
        """
    ).strip()

    extra_paths = [str(workdir)]
    mlib = workdir / "metron_lib"
    if mlib.is_dir():
        extra_paths.append(str(mlib))

    with tempfile.TemporaryDirectory(prefix="csb_mathcode_") as tmp:
        code_path = Path(tmp) / "agent_code.py"
        runner_path = Path(tmp) / "runner.py"
        code_path.write_text(code, encoding="utf-8")
        runner_path.write_text(runner, encoding="utf-8")
        try:
            proc = subprocess.run(
                [str(PYTHON_BIN), str(runner_path), str(code_path), json.dumps(extra_paths)],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False, "", f"MathCode execution timed out after {timeout}s"

        log = (proc.stdout or "") + (proc.stderr or "")
        line = ""
        for raw in reversed((proc.stdout or "").splitlines()):
            raw = raw.strip()
            if raw.startswith("{"):
                line = raw
                break
        if not line:
            return False, "", log.strip() or f"Runner failed with exit code {proc.returncode}"
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            return False, "", log.strip()
        if not payload.get("ok"):
            return False, "", str(payload.get("error") or log).strip()
        return True, str(payload.get("result") or "").strip(), log.strip()


def _grade_investorbench(spec: CSBSpecRecord, workdir: Path) -> GradeResult:
    """Invoke exact upstream investorbench_eval.py in a race-free isolated subprocess."""
    out_file = workdir / f"task_{spec.csb_task_id:03d}_output.json"
    if not out_file.is_file():
        return GradeResult(
            passed=False,
            primary_score=0.0,
            upstream_inline_parity=0.0,
            faults=("FORMAT_MISSING_OUTPUT_FILE",),
            privileged_feedback={
                "domain": spec.domain,
                "eval_type": "programmatic",
                "source": "InvestorBench",
                "signature": "investorbench_missing_output",
                "message": f"Missing required output file task_{spec.csb_task_id:03d}_output.json",
                "code_sinkable": False,
            },
            secondary_metrics={"upstream_inline_parity": 0.0},
        )

    data_root = workdir / "data" if (workdir / "data").is_dir() else (spec.data_dir or workdir)
    script = textwrap.dedent(
        """
        import json, sys
        sys.path.insert(0, sys.argv[1])
        tid = int(sys.argv[2])
        import investorbench_eval as ib
        try:
            ib.assert_investorbench_submission(tid)
            print(json.dumps({"passed": True, "metrics": ib.LAST_METRICS_BY_TASK.get(tid, {})}))
        except AssertionError as exc:
            print(json.dumps({"passed": False, "error": str(exc), "metrics": ib.LAST_METRICS_BY_TASK.get(tid, {})}))
        except Exception as exc:
            print(json.dumps({"passed": False, "error": f"{type(exc).__name__}: {exc}", "metrics": {}}))
        """
    ).strip()

    env = dict(os.environ)
    env["INVESTORBENCH_DATA_ROOT"] = str(data_root)
    env["INVESTORBENCH_OUTPUT_ROOT"] = str(workdir)
    proc = subprocess.run(
        [str(PYTHON_BIN), "-c", script, str(spec.tests_dir), str(spec.csb_task_id)],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    payload = {}
    for line in reversed((proc.stdout or "").splitlines()):
        if line.strip().startswith("{"):
            try:
                payload = json.loads(line.strip())
                break
            except json.JSONDecodeError:
                pass
    passed = bool(payload.get("passed", False))
    err_msg = str(payload.get("error") or proc.stderr or "").strip()
    ib_metrics = payload.get("metrics") or {}
    if passed:
        return GradeResult(
            passed=True,
            primary_score=1.0,
            upstream_inline_parity=1.0,
            faults=(),
            privileged_feedback={
                "domain": spec.domain,
                "eval_type": "programmatic",
                "source": "InvestorBench",
                "message": "PASSED InvestorBench vs Buy & Hold on CR, Sharpe, MDD, and AV.",
                "metrics": ib_metrics,
            },
            secondary_metrics={"upstream_inline_parity": 1.0},
        )

    lower_err = err_msg.lower()
    if "underperforms buy & hold" in lower_err:
        faults = ("NUMERIC_ACCURACY_INVESTORBENCH_UNDERPERFORM",)
        sig = "investorbench_calc_underperform"
        sinkable = True
    elif "json" in lower_err or "daily_positions" in lower_err or "missing position" in lower_err or "unexpected dates" in lower_err:
        faults = ("SCHEMA_INVESTORBENCH_POSITIONS_INVALID",)
        sig = "investorbench_schema_format"
        sinkable = True
    else:
        faults = ("SOLVER_ERROR_INVESTORBENCH",)
        sig = "investorbench_solver_error"
        sinkable = True

    return GradeResult(
        passed=False,
        primary_score=0.0,
        upstream_inline_parity=0.0,
        faults=faults,
        privileged_feedback={
            "domain": spec.domain,
            "eval_type": "programmatic",
            "source": "InvestorBench",
            "signature": sig,
            "message": err_msg[:1200],
            "code_sinkable": sinkable,
        },
        secondary_metrics={"upstream_inline_parity": 0.0},
    )


def _grade_clawbench(spec: CSBSpecRecord, workdir: Path) -> GradeResult:
    """Invoke exact upstream clawbench_eval.py in a race-free isolated subprocess."""
    ws = workdir / "workspace"
    data_root = workdir / "data" if (workdir / "data").is_dir() else (spec.data_dir or workdir)
    script = textwrap.dedent(
        """
        import json, sys
        from pathlib import Path
        sys.path.insert(0, sys.argv[1])
        tid = int(sys.argv[2])
        ws = Path(sys.argv[3])
        import clawbench_eval as cb
        try:
            cb.assert_clawbench_submission(tid, workspace=ws)
            info = getattr(cb.assert_clawbench_submission, "_last_info", {})
            print(json.dumps({"passed": True, "info": info}))
        except AssertionError as exc:
            print(json.dumps({"passed": False, "error": str(exc)}))
        except Exception as exc:
            print(json.dumps({"passed": False, "error": f"{type(exc).__name__}: {exc}"}))
        """
    ).strip()

    env = dict(os.environ)
    env["CLAW_WORKSPACE"] = str(ws)
    env["CLAWBENCH_DATA_ROOT"] = str(data_root)
    env["CLAWBENCH_OUTPUT_ROOT"] = str(workdir)
    proc = subprocess.run(
        [str(PYTHON_BIN), "-c", script, str(spec.tests_dir), str(spec.csb_task_id), str(ws)],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    payload = {}
    for line in reversed((proc.stdout or "").splitlines()):
        if line.strip().startswith("{"):
            try:
                payload = json.loads(line.strip())
                break
            except json.JSONDecodeError:
                pass
    passed = bool(payload.get("passed", False))
    err_msg = str(payload.get("error") or proc.stderr or "").strip()

    if passed:
        return GradeResult(
            passed=True,
            primary_score=1.0,
            upstream_inline_parity=1.0,
            faults=(),
            privileged_feedback={
                "domain": spec.domain,
                "eval_type": "programmatic",
                "source": "claw-bench",
                "message": "PASSED claw-bench programmatic verifier.",
            },
            secondary_metrics={"upstream_inline_parity": 1.0},
        )

    lower_err = err_msg.lower()
    if "missing" in lower_err or "not found" in lower_err or "no valid" in lower_err:
        faults = ("FORMAT_MISSING_OUTPUT_FILE",)
        sig = f"clawbench_{spec.domain}_missing_output"
    elif "key" in lower_err or "json" in lower_err or "rounded" in lower_err or "column" in lower_err:
        faults = ("SCHEMA_CLAWBENCH_FORMAT_FAIL",)
        sig = f"clawbench_{spec.domain}_schema_rounding"
    else:
        faults = ("NUMERIC_ACCURACY_CLAWBENCH_FAIL",)
        sig = f"clawbench_{spec.domain}_numeric_calc"

    return GradeResult(
        passed=False,
        primary_score=0.0,
        upstream_inline_parity=0.0,
        faults=faults,
        privileged_feedback={
            "domain": spec.domain,
            "eval_type": "programmatic",
            "source": "claw-bench",
            "signature": sig,
            "message": err_msg[:1200],
            "code_sinkable": True,
        },
        secondary_metrics={"upstream_inline_parity": 0.0},
    )


def _grade_mathcode(spec: CSBSpecRecord, workdir: Path) -> GradeResult:
    """Grade math-100 MathCode task with BOTH sympy_canonical AND upstream_inline_parity."""
    out_file = workdir / f"task_{spec.csb_task_id:03d}_output.json"
    if not out_file.is_file():
        return GradeResult(
            passed=False,
            primary_score=0.0,
            upstream_inline_parity=0.0,
            faults=("FORMAT_MISSING_OUTPUT_FILE",),
            privileged_feedback={
                "domain": spec.domain,
                "eval_type": "programmatic",
                "source": "mathcode",
                "signature": "mathcode_missing_output",
                "message": f"Missing output file task_{spec.csb_task_id:03d}_output.json",
                "code_sinkable": False,
            },
            secondary_metrics={"upstream_inline_parity": 0.0},
        )

    try:
        data = json.loads(out_file.read_text(encoding="utf-8"))
    except Exception as exc:
        return GradeResult(
            passed=False,
            primary_score=0.0,
            upstream_inline_parity=0.0,
            faults=("SCHEMA_INVALID_JSON",),
            privileged_feedback={
                "domain": spec.domain,
                "eval_type": "programmatic",
                "source": "mathcode",
                "signature": "mathcode_invalid_json",
                "message": f"Invalid JSON in output file: {exc}",
                "code_sinkable": False,
            },
            secondary_metrics={"upstream_inline_parity": 0.0},
        )

    code = _extract_mathcode(data)
    if not code:
        return GradeResult(
            passed=False,
            primary_score=0.0,
            upstream_inline_parity=0.0,
            faults=("FORMAT_MISSING_FIELD",),
            privileged_feedback={
                "domain": spec.domain,
                "eval_type": "programmatic",
                "source": "mathcode",
                "signature": "mathcode_missing_code_field",
                "message": "MathCode output JSON must include runnable Python in field 'code'.",
                "code_sinkable": False,
            },
            secondary_metrics={"upstream_inline_parity": 0.0},
        )

    ok, result_text, log = _execute_mathcode(code, workdir)
    if not ok or not result_text:
        return GradeResult(
            passed=False,
            primary_score=0.0,
            upstream_inline_parity=0.0,
            faults=("SOLVER_RUNTIME_ERROR",),
            privileged_feedback={
                "domain": spec.domain,
                "eval_type": "programmatic",
                "source": "mathcode",
                "signature": "mathcode_exec_runtime_error",
                "message": f"MathCode execution failed or returned empty result: {log[-800:]}",
                "code_sinkable": True,
            },
            secondary_metrics={"upstream_inline_parity": 0.0},
        )

    raw_expected = spec.answer.strip()
    canonical_expected = MATHCODE_TRUNCATED_ANSWER_REPAIRS.get(spec.csb_task_id, raw_expected)
    grader = spec.answer_grader or ("numeric" if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", canonical_expected) else "exact_match")
    tol = spec.numeric_tolerance

    canonical_pass = sympy_canonical_match(
        canonical_expected, result_text, grader, numeric_tolerance=tol
    )
    # Upstream parity uses raw unmodified spec answer & upstream math_equiv behavior
    upstream_pass = upstream_inline_qa_score(
        raw_expected, result_text, grader, numeric_tolerance=tol
    )
    if upstream_pass == 0.0 and grader == "exact_match":
        # Check upstream math_equiv normalize_exact (without broken sympify)
        if _normalize_math_exact(raw_expected) == _normalize_math_exact(result_text):
            upstream_pass = 1.0

    sec: dict[str, float] = {
        "upstream_inline_parity": float(upstream_pass),
        "upstream_spec_truncated": 1.0 if spec.csb_task_id in MATHCODE_TRUNCATED_ANSWER_REPAIRS else 0.0,
    }
    if canonical_pass:
        return GradeResult(
            passed=True,
            primary_score=1.0,
            upstream_inline_parity=float(upstream_pass),
            faults=(),
            privileged_feedback={
                "domain": spec.domain,
                "eval_type": "programmatic",
                "source": "mathcode",
                "code_result": result_text,
                "message": f"PASSED MathCode (runtime result={result_text!r}).",
            },
            secondary_metrics=sec,
        )

    return GradeResult(
        passed=False,
        primary_score=0.0,
        upstream_inline_parity=float(upstream_pass),
        faults=("NUMERIC_ACCURACY_FAIL",),
        privileged_feedback={
            "domain": spec.domain,
            "eval_type": "programmatic",
            "source": "mathcode",
            "signature": "mathcode_wrong_result_calc",
            "code_result": result_text,
            "message": f"MathCode executed cleanly (result={result_text!r}) but did not match reference.",
            "code_sinkable": True,
        },
        secondary_metrics=sec,
    )


def _diagnose_qa_mismatch(
    expected: str,
    actual: str,
    eval_type: str,
    domain: str,
) -> tuple[tuple[str, ...], str, str, bool]:
    """Emit informative, non-leaking diagnostic fault codes for QA mismatches."""
    if eval_type == "f1":
        return (
            ("FORMAT_F1_LOW_OVERLAP",),
            f"{domain}_f1_low_overlap",
            f"INCORRECT (F1 below threshold; actual answer={actual!r}). Provide concise text matching source terminology.",
            False,
        )

    # Check if numeric value matches up to scale factor (100x / 1000x / 1e6x / sign) -> unit convention bug!
    try:
        e_val = _parse_numeric_plain(expected)
        a_val = _parse_numeric_plain(actual)
        if abs(e_val) > 1e-12 and abs(a_val) > 1e-12:
            ratio = a_val / e_val
            for factor, label in [
                (100.0, "100x (percent vs decimal)"),
                (0.01, "0.01x (decimal vs percent)"),
                (1000.0, "1000x (thousands unit scaling)"),
                (0.001, "0.001x (thousands unit scaling)"),
                (1e6, "1e6x (millions unit scaling)"),
                (1e-6, "1e-6x (millions unit scaling)"),
                (-1.0, "sign inversion"),
            ]:
                if abs(ratio - factor) / abs(factor) < 0.02:
                    return (
                        ("UNIT_CONVENTION_MISMATCH",),
                        f"{domain}_unit_conversion_calc",
                        f"INCORRECT: actual={actual!r} is off by {label}; verify table unit scale/percent convention.",
                        True,
                    )
            if abs(e_val - a_val) / max(abs(e_val), 1e-12) <= 1e-4:
                return (
                    ("FORMAT_EXACT_MISMATCH",),
                    f"{domain}_format_exact_convention",
                    f"INCORRECT: actual={actual!r} has matching numeric value but wrong exact string/unit formatting.",
                    False,
                )
    except (ValueError, ZeroDivisionError):
        pass

    if eval_type == "numeric":
        return (
            ("NUMERIC_ACCURACY_FAIL",),
            f"{domain}_numeric_calc_error",
            f"INCORRECT numeric answer (actual={actual!r}); check arithmetic/formula with Python.",
            True,
        )

    if domain == "math":
        return (
            ("SOLVER_ERROR_SYMPY_MISMATCH",),
            "math_symbolic_calc_error",
            f"INCORRECT math answer (actual={actual!r}); verify symbolic/algebraic computation with SymPy.",
            True,
        )

    return (
        ("FORMAT_EXACT_MISMATCH",),
        f"{domain}_exact_match_format",
        f"INCORRECT exact_match answer (actual={actual!r}); check exact span/unit formatting and separator (` | `).",
        False,
    )


def grade_submission(task: OuterTask, spec: CSBSpecRecord, workdir: Path) -> GradeResult:
    """Deterministically grade a completed episode workspace with zero Docker & zero API keys."""
    if spec.eval_type == "programmatic":
        if task.metadata.get("is_investorbench"):
            return _grade_investorbench(spec, workdir)
        if task.metadata.get("is_mathcode"):
            return _grade_mathcode(spec, workdir)
        return _grade_clawbench(spec, workdir)

    out_file = workdir / f"task_{spec.csb_task_id:03d}_output.json"
    if not out_file.is_file():
        return GradeResult(
            passed=False,
            primary_score=0.0,
            upstream_inline_parity=0.0,
            faults=("FORMAT_MISSING_OUTPUT_FILE",),
            privileged_feedback={
                "domain": spec.domain,
                "eval_type": spec.eval_type,
                "source": spec.source,
                "signature": f"{spec.domain}_missing_output_file",
                "message": f"Missing required output JSON file task_{spec.csb_task_id:03d}_output.json",
                "code_sinkable": False,
            },
            secondary_metrics={"upstream_inline_parity": 0.0},
        )

    try:
        data = json.loads(out_file.read_text(encoding="utf-8"))
    except Exception as exc:
        return GradeResult(
            passed=False,
            primary_score=0.0,
            upstream_inline_parity=0.0,
            faults=("SCHEMA_INVALID_JSON",),
            privileged_feedback={
                "domain": spec.domain,
                "eval_type": spec.eval_type,
                "source": spec.source,
                "signature": f"{spec.domain}_invalid_json",
                "message": f"Output file is not valid JSON: {exc}",
                "code_sinkable": False,
            },
            secondary_metrics={"upstream_inline_parity": 0.0},
        )

    actual = _extract_qa_answer(data)
    if not actual:
        return GradeResult(
            passed=False,
            primary_score=0.0,
            upstream_inline_parity=0.0,
            faults=("FORMAT_MISSING_FIELD",),
            privileged_feedback={
                "domain": spec.domain,
                "eval_type": spec.eval_type,
                "source": spec.source,
                "signature": f"{spec.domain}_missing_answer_field",
                "message": f"No non-empty 'answer' field found in JSON (keys={list(data.keys()) if isinstance(data, dict) else type(data).__name__}).",
                "code_sinkable": False,
            },
            secondary_metrics={"upstream_inline_parity": 0.0},
        )

    expected = spec.answer.strip()
    upstream_score = upstream_inline_qa_score(
        expected, actual, spec.eval_type, numeric_tolerance=spec.numeric_tolerance
    )

    if spec.eval_type == "f1":
        f1 = round(token_f1(actual, expected), 4)
        passed = f1 >= spec.f1_threshold
        primary = f1
    elif spec.domain == "math":
        passed = sympy_canonical_match(
            expected, actual, spec.eval_type, numeric_tolerance=spec.numeric_tolerance
        )
        primary = 1.0 if passed else 0.0
    else:
        primary = upstream_score
        passed = primary >= 1.0

    sec = {"upstream_inline_parity": float(upstream_score)}
    if passed:
        return GradeResult(
            passed=True,
            primary_score=float(primary),
            upstream_inline_parity=float(upstream_score),
            faults=(),
            privileged_feedback={
                "domain": spec.domain,
                "eval_type": spec.eval_type,
                "source": spec.source,
                "actual_answer": actual,
                "message": f"CORRECT (score={primary:.4f}, actual={actual!r}).",
            },
            secondary_metrics=sec,
        )

    faults, sig, msg, sinkable = _diagnose_qa_mismatch(expected, actual, spec.eval_type, spec.domain)
    return GradeResult(
        passed=False,
        primary_score=float(primary),
        upstream_inline_parity=float(upstream_score),
        faults=faults,
        privileged_feedback={
            "domain": spec.domain,
            "eval_type": spec.eval_type,
            "source": spec.source,
            "actual_answer": actual,
            "signature": sig,
            "message": msg,
            "code_sinkable": sinkable,
        },
        secondary_metrics=sec,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 4. Codex `gpt-6.2-sol` Subprocess Wrapper & Forensic Telemetry Parser
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class CodexRunResult:
    exit_code: int
    wall_sec: float
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    reasoning_output_tokens: int
    n_turns: int
    shell_commands: list[dict[str, Any]]
    last_message: str
    timed_out: bool
    errors: list[str]


def parse_codex_events(events_path: Path) -> dict[str, Any]:
    """Parse codex --json JSONL stream for exact tokens, turns, shell commands, and errors."""
    usage = {
        "input_tokens": 0,
        "cached_input_tokens": 0,
        "output_tokens": 0,
        "reasoning_output_tokens": 0,
    }
    n_turns = 0
    commands: list[dict[str, Any]] = []
    errors: list[str] = []
    last_agent_msg = ""

    if not events_path.is_file():
        return {"usage": usage, "n_turns": 0, "commands": [], "errors": ["missing events.jsonl"], "last_agent_msg": ""}

    for raw in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = raw.strip()
        if not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except json.JSONDecodeError:
            continue
        etype = ev.get("type")
        if etype == "error":
            errors.append(str(ev.get("message", "")))
        elif etype == "turn.completed":
            n_turns += 1
            u = ev.get("usage") or {}
            for k in usage:
                usage[k] += int(u.get(k, 0) or 0)
        elif etype == "item.completed":
            item = ev.get("item") or {}
            itype = item.get("type")
            if itype == "agent_message":
                last_agent_msg = str(item.get("text", ""))
            elif itype == "command_execution":
                commands.append(
                    {
                        "command": str(item.get("command", "")),
                        "exit_code": item.get("exit_code"),
                    }
                )
    return {
        "usage": usage,
        "n_turns": n_turns,
        "commands": commands,
        "errors": errors,
        "last_agent_msg": last_agent_msg,
    }


def _run_codex_once(
    *,
    cmd: list[str],
    prompt: str,
    events_path: Path,
    stderr_path: Path,
    final_md: Path,
    timeout_sec: int,
    proc_env: dict[str, str],
) -> tuple[int, float, bool]:
    """Run codex once, streaming stdout JSONL so post-turn.completed exit hangs never fake timeouts."""
    t0 = time.monotonic()
    timed_out = False
    turn_done = threading.Event()

    with events_path.open("w", encoding="utf-8") as ev_f, stderr_path.open("w", encoding="utf-8") as err_f:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err_f,
            text=True,
            bufsize=1,
            env=proc_env,
        )

        def _feed_stdin() -> None:
            try:
                assert proc.stdin is not None
                proc.stdin.write(prompt)
                proc.stdin.close()
            except Exception:
                pass

        def _read_stdout() -> None:
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    ev_f.write(line)
                    ev_f.flush()
                    if '"turn.completed"' in line:
                        try:
                            obj = json.loads(line.strip())
                            if obj.get("type") == "turn.completed":
                                turn_done.set()
                        except json.JSONDecodeError:
                            pass
            except Exception:
                pass

        t_in = threading.Thread(target=_feed_stdin, daemon=True)
        t_out = threading.Thread(target=_read_stdout, daemon=True)
        t_in.start()
        t_out.start()

        deadline = t0 + float(timeout_sec)
        rc = -1
        while True:
            polled = proc.poll()
            if polled is not None:
                rc = polled
                break
            if turn_done.is_set():
                # Give codex up to 8s to flush -o final_md and exit cleanly after turn.completed
                try:
                    rc = proc.wait(timeout=8.0)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=3.0)
                    rc = 0
                break
            if time.monotonic() >= deadline:
                timed_out = True
                proc.kill()
                try:
                    proc.wait(timeout=5.0)
                except Exception:
                    pass
                rc = -9
                break
            time.sleep(0.25)

        t_in.join(timeout=2.0)
        t_out.join(timeout=3.0)

    return rc, time.monotonic() - t0, timed_out


def run_codex_exec(
    *,
    prompt: str,
    workdir: Path,
    log_dir: Path,
    tag: str,
    model: str = DEFAULT_MODEL,
    profile: str = DEFAULT_PROFILE,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    timeout_sec: int = 450,
    max_zero_token_retries: int = 1,
) -> CodexRunResult:
    """Execute one non-interactive Codex CLI turn with full JSONL token telemetry."""
    log_dir.mkdir(parents=True, exist_ok=True)
    events_path = log_dir / f"{tag}_events.jsonl"
    stderr_path = log_dir / f"{tag}_stderr.log"
    final_md = log_dir / f"{tag}_last.md"
    (log_dir / f"{tag}_prompt.txt").write_text(prompt, encoding="utf-8")

    cmd = [
        str(CODEX_BIN),
        "--profile",
        profile,
        "-m",
        model,
        "-c",
        f'model_reasoning_effort="{reasoning_effort}"',
        "exec",
        "--approve-for-me",
        "--skip-git-repo-check",
        "--ephemeral",
        "--json",
        "-C",
        str(workdir),
        "-o",
        str(final_md),
        "-",
    ]

    proc_env = dict(os.environ)
    proc_env["PATH"] = f"{PYTHON_BIN.parent}:{proc_env.get('PATH', '')}"

    total_wall = 0.0
    rc = -1
    timed_out = False
    parsed: dict[str, Any] = {}
    for attempt in range(max_zero_token_retries + 1):
        rc, wall, timed_out = _run_codex_once(
            cmd=cmd,
            prompt=prompt,
            events_path=events_path,
            stderr_path=stderr_path,
            final_md=final_md,
            timeout_sec=timeout_sec,
            proc_env=proc_env,
        )
        total_wall += wall
        parsed = parse_codex_events(events_path)
        u = parsed["usage"]
        # If turn.completed already arrived, treat as completed even if shutdown hung
        if int(parsed["n_turns"]) > 0:
            timed_out = False
            break
        # Retry once ONLY on transient network timeout with zero billed tokens
        if timed_out and int(u["input_tokens"]) == 0 and int(u["output_tokens"]) == 0 and attempt < max_zero_token_retries:
            time.sleep(3.0)
            continue
        break

    last_msg = ""
    if final_md.is_file():
        last_msg = final_md.read_text(encoding="utf-8", errors="replace").strip()
    if not last_msg:
        last_msg = parsed.get("last_agent_msg", "")

    u = parsed["usage"]
    return CodexRunResult(
        exit_code=rc,
        wall_sec=total_wall,
        input_tokens=int(u["input_tokens"]),
        cached_input_tokens=int(u["cached_input_tokens"]),
        output_tokens=int(u["output_tokens"]),
        reasoning_output_tokens=int(u["reasoning_output_tokens"]),
        n_turns=int(parsed["n_turns"]),
        shell_commands=list(parsed["commands"]),
        last_message=last_msg,
        timed_out=timed_out,
        errors=list(parsed["errors"]),
    )


def detect_used_lib_modules(workdir: Path, commands: Sequence[dict[str, Any]], available_mods: Sequence[str]) -> list[str]:
    """Forensically detect which metron_lib/*.py modules were actually referenced/imported."""
    if not available_mods:
        return []
    haystack_parts = [str(c.get("command", "")) for c in commands]
    for p in workdir.glob("*.py"):
        try:
            haystack_parts.append(p.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            pass
    haystack = "\n".join(haystack_parts)
    used: list[str] = []
    for mod in available_mods:
        if re.search(rf"\b(?:metron_lib\.{re.escape(mod)}|{re.escape(mod)})\b", haystack):
            used.append(f"code_lib:{mod}")
    return used


def _summarize_lib_module(mod_path: Path) -> str:
    """Return a concise 1-line API signature index for one read-only metron_lib/*.py module."""
    try:
        tree = ast.parse(mod_path.read_text(encoding="utf-8", errors="replace"))
        fns: list[str] = []
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("_") and node.name != "self_test":
                args = [a.arg for a in node.args.args]
                fns.append(f"{node.name}({', '.join(args[:5])})")
        sig_str = ", ".join(fns[:8]) if fns else "(helper module)"
        return f"- `metron_lib/{mod_path.name}`: {sig_str}"
    except Exception:
        return f"- `metron_lib/{mod_path.name}`"


def build_solver_prompt(
    task: OuterTask,
    *,
    extra_context: str = "",
    lib_dir: Path | None = None,
    lib_modules: Sequence[str] = (),
    prose_skill_names: Sequence[str] = (),
) -> str:
    """Assemble the clean solver prompt with zero leakage of ground-truth answers."""
    parts: list[str] = [
        "You are solving a standalone benchmark task inside your current working directory.",
        f"Environment note: Python with numpy, scipy, pandas, and sympy is available via `python` / `{PYTHON_BIN}`.",
        "This directory is NOT a git repository and `rg` is unavailable; do not waste turns running `git status`, `rg`, or recursive directory scans.",
        "All relative paths (`task_NNN_output.json`, `workspace/...`, `data/...`) refer to files inside your current working directory.",
        "Do NOT search outside your current working directory. Solve rigorously, verify calculations with Python when helpful, and write the exact required output file(s) concisely.",
    ]
    if lib_modules:
        if lib_dir is not None and lib_dir.is_dir():
            sig_lines = "\n".join(
                _summarize_lib_module(lib_dir / f"{m}.py")
                for m in lib_modules
                if (lib_dir / f"{m}.py").is_file()
            )
        else:
            sig_lines = "\n".join(f"- `metron_lib/{m}.py`" for m in lib_modules)
        parts.append(
            f"\n## Verified Reusable Python Helpers (Read-Only)\n"
            f"The following unit-tested helper modules are mounted read-only under `metron_lib/`:\n"
            f"{sig_lines}\n"
            f"Import them directly in Python (`import sys; sys.path.insert(0, '.'); from metron_lib import ...`) whenever relevant to save time and avoid re-implementing error-prone calculations."
        )
    if prose_skill_names:
        parts.append(
            f"\n## Accumulated Prose Skills (Read-Only)\n"
            f"Saved Markdown skills are mounted under `skills/`: {', '.join(prose_skill_names)}."
        )
    if extra_context.strip():
        parts.append(f"\n## Harness Context\n{extra_context.strip()}")
    parts.append(f"\n## Task ({task.task_id})\n{task.prompt}")
    return "\n".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Checkpoint / Resume Helpers & Outcome Serialization
# ─────────────────────────────────────────────────────────────────────────────


def outcome_from_dict(data: Mapping[str, Any]) -> EpisodeOutcome:
    return EpisodeOutcome(
        task_id=str(data["task_id"]),
        gen_id=str(data.get("gen_id", "gen_0000")),
        bundle_digest=str(data.get("bundle_digest", "")),
        passed=bool(data.get("passed", False)),
        primary_score=float(data.get("primary_score", 0.0)),
        higher_is_better=bool(data.get("higher_is_better", True)),
        secondary_metrics={k: float(v) for k, v in (data.get("secondary_metrics") or {}).items()},
        faults=tuple(str(f) for f in (data.get("faults") or ())),
        cost=EpisodeCost.from_dict(data.get("cost") or {}),
        artifacts_used=tuple(str(a) for a in (data.get("artifacts_used") or ())),
        privileged_feedback=dict(data.get("privileged_feedback") or {}),
        extra=dict(data.get("extra") or {}),
    )


def append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(record), sort_keys=True, ensure_ascii=False) + "\n")
        fh.flush()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            rows.append(json.loads(s))
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# 6. Arm 3 (Prose Skill Updater) & Arm 4 (Metron Meta-Evolver) LLM Callers
# ─────────────────────────────────────────────────────────────────────────────


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Robustly parse a JSON object from model output or fenced block."""
    raw = text.strip()
    if not raw:
        return None
    # Try direct parse first
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # Try fenced json block
    for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    # Fallback: largest brace span
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(raw[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


def _run_prose_skill_reflection(
    *,
    skills_dir: Path,
    task: OuterTask,
    outcome: EpisodeOutcome,
    log_dir: Path,
    scratch_root: Path,
    model: str,
    profile: str,
    reasoning_effort: str,
) -> EpisodeCost:
    """Arm 3 (`text_only_skill_lib`): upstream codex-seq Turn-3 Markdown skill creator/updater."""
    skills_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(p.name for p in skills_dir.glob("*.md"))
    existing_summary = "\n".join(
        f"- {p.name} ({len(p.read_text(encoding='utf-8'))} chars)" for p in sorted(skills_dir.glob("*.md"))
    ) or "(none yet)"

    scratch = scratch_root / f"reflect_{task.task_id}"
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    work_skills = scratch / "skills"
    shutil.copytree(skills_dir, work_skills)

    prompt = textwrap.dedent(
        f"""
        You are maintaining a Markdown-only skill library (`skills/*.md`) for continual learning across tasks.
        You just completed task `{task.task_id}` (domain={task.domain}, eval_type={task.metadata.get('eval_type')}, source={task.metadata.get('source')}).

        Outcome:
        - passed: {outcome.passed}
        - primary_score: {outcome.primary_score:.4f}
        - faults: {list(outcome.faults)}
        - verifier_feedback: {json.dumps(outcome.privileged_feedback, ensure_ascii=False)[:1000]}

        Existing Markdown skills in `skills/`:
        {existing_summary}

        Rules (Prose-Only Skill Library baseline):
        0. This directory is NOT a git repo and `rg` is unavailable; do not run `git status`, `rg`, or recursive scans.
        1. You may ONLY create or edit Markdown files inside `skills/*.md`. Do NOT write Python library modules.
        2. Capture reusable formulas, workflows, schema conventions, pitfalls, or checklists learned from this completed task in concise Markdown inside `skills/` (either updating an existing `.md` file or creating a new topic `.md` file).
        3. Do NOT delete other skills. Make your update quickly in 1-2 turns and reply with a 1-line summary.
        """
    ).strip()

    run = run_codex_exec(
        prompt=prompt,
        workdir=scratch,
        log_dir=log_dir,
        tag=f"reflect_{task.task_id}",
        model=model,
        profile=profile,
        reasoning_effort=reasoning_effort,
        timeout_sec=240,
    )
    # Persist unconditionally (no regression gate, no cap, no pruning — faithful to upstream CSB!)
    for md in work_skills.glob("*.md"):
        if md.is_file():
            shutil.copy2(md, skills_dir / md.name)

    return EpisodeCost(
        compute_sec=run.wall_sec,
        wall_sec=run.wall_sec,
        meta_evolver_tokens=run.input_tokens + run.output_tokens,
    )


def _load_prose_skills_context(skills_dir: Path, max_inject_chars: int = 32000) -> tuple[str, list[str], int]:
    """Load accumulated Arm 3 Markdown skills; returns (injected_text, names, total_disk_chars)."""
    if not skills_dir.is_dir():
        return "", [], 0
    md_files = sorted(p for p in skills_dir.glob("*.md") if p.is_file())
    if not md_files:
        return "", [], 0
    names = [p.name for p in md_files]
    blocks: list[str] = []
    total_chars = 0
    for p in md_files:
        txt = p.read_text(encoding="utf-8", errors="replace").strip()
        total_chars += len(txt)
        blocks.append(f"### Skill: {p.name}\n{txt}")
    joined = "\n\n".join(blocks)
    if len(joined) > max_inject_chars:
        joined = joined[:max_inject_chars] + "\n\n[...truncated for prompt safety limit; full files in skills/...]"
    return joined, names, total_chars


def _verify_lib_module_subprocess(mod_name: str, source: str) -> tuple[bool, str]:
    """Independently verify syntax, clean import, and optional self_test() of a code/lib module."""
    with tempfile.TemporaryDirectory(prefix="metron_lib_test_") as tmp:
        mod_path = Path(tmp) / f"{mod_name}.py"
        mod_path.write_text(source, encoding="utf-8")
        runner = textwrap.dedent(
            """
            import importlib.util, sys
            path = sys.argv[1]
            name = sys.argv[2]
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if hasattr(mod, "self_test") and callable(mod.self_test):
                mod.self_test()
            print("LIB_SELF_TEST_OK")
            """
        ).strip()
        try:
            proc = subprocess.run(
                [str(PYTHON_BIN), "-c", runner, str(mod_path), mod_name],
                capture_output=True,
                text=True,
                timeout=30,
            )
        except subprocess.TimeoutExpired:
            return False, "code/lib self_test timed out after 30s"
        if proc.returncode != 0 or "LIB_SELF_TEST_OK" not in (proc.stdout or ""):
            return False, f"code/lib verification failed: {(proc.stderr or proc.stdout)[-800:]}"
        return True, "ok"


class LiveCodexMetaProposer:
    """Real `gpt-6.2-sol` Meta-Evolver implementing Metron's MetaProposer protocol.

    Sees ONLY `H_k` + `BottleneckDiagnosis` + `failed_mutations` + summaries of ALREADY
    completed tasks (NEVER future tasks!). Enforces strict One-Factor-at-a-Time proposals.
    """

    def __init__(
        self,
        *,
        scratch_root: Path,
        log_dir: Path,
        history_fn: Any,
        model: str = DEFAULT_MODEL,
        profile: str = DEFAULT_PROFILE,
        reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    ) -> None:
        self.scratch_root = scratch_root
        self.log_dir = log_dir
        self.history_fn = history_fn
        self.model = model
        self.profile = profile
        self.reasoning_effort = reasoning_effort
        self.last_proposal_cost = EpisodeCost()
        self._call_counter = 0

    def propose(
        self,
        bundle: HarnessBundle,
        diagnosis: BottleneckDiagnosis,
        failed_mutations: Sequence[dict[str, Any]],
        allowed_axes: Sequence[str],
    ) -> HarnessMutation | None:
        # 1. Deterministic fast-path for pure metabolism_prune when allowed
        if tuple(allowed_axes) == ("metabolism_prune",) or (
            diagnosis.dominant_route == "metabolism_prune" and "metabolism_prune" in allowed_axes
        ):
            prune_mut = propose_prune_mutation(bundle, diagnosis, min_unused_episodes=2)
            if prune_mut is not None:
                self.last_proposal_cost = EpisodeCost()
                return prune_mut

        self._call_counter += 1
        call_tag = f"meta_{self._call_counter:03d}_{bundle.gen_id}"
        scratch = self.scratch_root / call_tag
        if scratch.exists():
            shutil.rmtree(scratch)
        scratch.mkdir(parents=True, exist_ok=True)

        # Summarize current H_k state concisely
        always_txt = bundle.read_always()
        lib_mods = bundle.list_lib_modules()
        triggers = [
            {
                "trigger_id": c.trigger_id,
                "match_domains": list(c.match_domains),
                "match_faults": list(c.match_faults),
                "match_keywords": list(c.match_keywords),
                "body_len": len(c.body),
                "body_preview": c.body[:200],
            }
            for c in bundle.load_triggers()
        ]
        episodics = [
            {
                "entry_id": e.entry_id,
                "task_id": e.task_id,
                "domain": e.domain,
                "fault_codes": list(e.fault_codes),
                "signature": e.signature,
                "lesson": e.lesson[:200],
            }
            for e in bundle.load_episodic()[-10:]
        ]
        recent_history = self.history_fn()[-6:]
        recent_failed_muts = list(failed_mutations)[-6:]

        # Keep allowed axes practical for ContinualSkillBench (code_orchestra is unused in solver_fn runner)
        effective_axes = [a for a in allowed_axes if a in ALL_MUTATION_AXES and a != "code_orchestra"]
        if not effective_axes:
            self.last_proposal_cost = EpisodeCost()
            return None

        prompt = textwrap.dedent(
            f"""
            You are the **Metron v0.5 Two-Substrate Meta-Evolver**. Your job is to propose EXACTLY ONE
            strict One-Factor-at-a-Time `HarnessMutation` to improve the Inner-Harness bundle `H_k`
            based ONLY on the diagnosis and PAST completed episodes (you never see future tasks).
            Environment note: This scratch directory is NOT a git repo and `rg` is unavailable; do NOT run `git status`, `rg`, or directory scans — all bundle state is provided below.

            ## Current Bundle State (`{bundle.gen_id}`, digest={bundle.bundle_digest[:12]})
            - `code/lib/` modules: {lib_mods}
            - `context/always.md` ({len(always_txt)} / {bundle.max_always_chars} chars): {always_txt[:500]!r}
            - `context/triggers/` ({len(triggers)} cards): {json.dumps(triggers, ensure_ascii=False)}
            - `context/episodic.jsonl` (recent): {json.dumps(episodics, ensure_ascii=False)}

            ## Diagnosis
            - dominant_route: {diagnosis.dominant_route}
            - reason: {diagnosis.reason}
            - fault_counts: {json.dumps(diagnosis.fault_counts)}
            - recurring_signatures: {json.dumps(diagnosis.recurring_signatures)}
            - unused_triggers: {list(diagnosis.unused_triggers)}
            - evidence_task_ids: {list(diagnosis.evidence_task_ids)}
            - **ALLOWED_AXES (you MUST choose one of these exact strings)**: {effective_axes}

            ## Past Completed Task Summaries (most recent)
            {json.dumps(recent_history, indent=2, ensure_ascii=False)}

            ## Previously Rejected Mutations (DO NOT repeat these!)
            {json.dumps(recent_failed_muts, indent=2, ensure_ascii=False)}

            ## Strict One-Factor Schema Rules
            Choose ONE `mutation_axis` from `ALLOWED_AXES`, or set `"action": "none"` if no clean improvement is warranted.
            Note: Whenever `code_lib` is in `ALLOWED_AXES`, ALWAYS prefer `code_lib` over `code_tool`.
            Exact allowed payload formats by axis:
            1. `code_lib`:
               - `mutation_target`: valid python module stem (e.g. `"investor_metrics"`, `"fin_calc"`, `"risk_analytics"`, `"sympy_helpers"`).
               - `payload`: `{{"action": "write", "source": "<complete, clean, well-documented Python module including def self_test(): ... with asserts>"}}`
               - Test your Python module with `{PYTHON_BIN}` inside your scratch dir BEFORE writing `proposal.json`!
               - Keep modules general-purpose and reusable across a task family (e.g., InvestorBench log-return/Sharpe/MDD/strategy optimizer, financial ratio/unit scaling/WACC/DCF/VaR helpers, SymPy algebraic/number-theory/modular solvers). NEVER hardcode specific task answers!
            2. `metabolism_sink` (ONLY when shrinking existing context — requires non-empty existing episodic/trigger/always text to remove!):
               - `mutation_target`: python module stem.
               - `payload`: `{{"lib_name": "<stem>", "source": "<tested python code with def self_test()>", "remove_episodic_signatures": [...], "remove_trigger_ids": [...]}}` (must strictly reduce `context_total_chars()`).
            3. `context_trigger`:
               - `mutation_target`: clean trigger id (e.g. `"fin_unit_scale"`, `"math_sympy_check"`).
               - `payload`: `{{"action": "upsert", "trigger_id": "<id>", "match_domains": ["finance"], "match_keywords": ["..."], "match_faults": [], "body": "<concise actionable checklist <= 600 chars>", "evidence_refs": [...]}}`
               - Must have at least one non-wildcard `match_domains` (not `"*"`), `match_keywords`, or `match_faults`.
            4. `context_episodic`:
               - `mutation_target`: unique entry_id (e.g. `"epi_{bundle.gen_id}_<short>"`).
               - `payload`: `{{"entry_id": "<id>", "task_id": "<tid>", "domain": "<domain>", "fault_codes": [...], "signature": "<short_sig>", "lesson": "<concise concrete lesson <= 350 chars>", "evidence_ref": "episode:<tid>", "metadata": {{"code_sinkable": true/false}}}}`
            5. `context_always`:
               - `mutation_target`: `"context/always.md"`
               - `payload`: `{{"mode": "replace", "content": "<concise cross-domain invariant, MUST be <= {bundle.max_always_chars} chars>"}}`
            6. `metabolism_prune`:
               - `mutation_target`: `"unused_triggers:<id>"` or `"context/always.md"`
               - `payload`: `{{"prune_trigger_ids": [...]}}` or `{{"new_always_text": "<shorter text>"}}`

            ## Required Output
            Write your single JSON object to `proposal.json` in your current directory (and also output it in your final message):
            ```json
            {{
              "action": "mutate",
              "mutation_axis": "<one of ALLOWED_AXES>",
              "mutation_target": "<target>",
              "summary": "<1-line summary>",
              "payload": {{ ... }},
              "evidence_refs": ["<task_id>"]
            }}
            ```
            Or `{{"action": "none", "reason": "..."}}` if no mutation is needed.
            """
        ).strip()

        run = run_codex_exec(
            prompt=prompt,
            workdir=scratch,
            log_dir=self.log_dir,
            tag=call_tag,
            model=self.model,
            profile=self.profile,
            reasoning_effort=self.reasoning_effort,
            timeout_sec=240,
        )
        self.last_proposal_cost = EpisodeCost(
            compute_sec=run.wall_sec,
            wall_sec=run.wall_sec,
            meta_evolver_tokens=run.input_tokens + run.output_tokens,
        )

        prop_file = scratch / "proposal.json"
        obj: dict[str, Any] | None = None
        if prop_file.is_file():
            try:
                raw_obj = json.loads(prop_file.read_text(encoding="utf-8"))
                if isinstance(raw_obj, dict):
                    obj = raw_obj
            except json.JSONDecodeError:
                pass
        if obj is None:
            obj = _extract_json_object(run.last_message)
        if not obj or str(obj.get("action", "mutate")).lower() == "none":
            return None

        axis = str(obj.get("mutation_axis") or "").strip()
        target = str(obj.get("mutation_target") or "").strip()
        summary = str(obj.get("summary") or f"Meta-Evolver {axis} on {target}").strip()
        payload = obj.get("payload")
        evidence_refs = tuple(str(x) for x in (obj.get("evidence_refs") or diagnosis.evidence_task_ids))

        if axis not in ALL_MUTATION_AXES or not target or not isinstance(payload, dict):
            return None

        # Independent unit-test verification before handing code_lib / metabolism_sink to engine
        if axis in ("code_lib", "metabolism_sink"):
            source = payload.get("source") or payload.get("code")
            if not isinstance(source, str) or not source.strip():
                return None
            mod_stem = re.sub(r"^code/lib/", "", str(payload.get("lib_name", target))).removesuffix(".py")
            ok_test, err_test = _verify_lib_module_subprocess(mod_stem, source)
            if not ok_test:
                # Attach verification failure note so caller can reject & log cleanly
                return HarnessMutation(
                    mutation_axis=axis,  # type: ignore[arg-type]
                    mutation_target=target,
                    summary=f"[FAILED_UNIT_TEST] {summary} ({err_test[:180]})",
                    payload={"__unit_test_failed__": err_test},
                    evidence_refs=evidence_refs,
                )

        try:
            return HarnessMutation(
                mutation_axis=axis,  # type: ignore[arg-type]
                mutation_target=target,
                summary=summary,
                payload=payload,
                evidence_refs=evidence_refs,
            )
        except ValueError:
            return None


# ─────────────────────────────────────────────────────────────────────────────
# 7. Arm Runners (4 Matched Arms, Crash-Safe Resume, Exact Cost Accounting)
# ─────────────────────────────────────────────────────────────────────────────


def _format_icl_context(completed_records: Sequence[dict[str, Any]], k: int = 4) -> str:
    """Format sliding window of last K=4 completed tasks & verifier feedback (Arm 2)."""
    window = list(completed_records)[-k:]
    if not window:
        return ""
    lines = [
        f"Recent {len(window)} completed task outcomes & verifier diagnostics (for learning conventions/pitfalls):"
    ]
    for rec in window:
        fb = rec.get("privileged_feedback") or {}
        msg = str(fb.get("message") or "")[:300]
        lines.append(
            f"- {rec['task_id']} (domain={rec.get('extra', {}).get('domain', '')}, "
            f"passed={rec['passed']}, score={rec['primary_score']:.4f}, "
            f"faults={rec.get('faults', [])}): {msg}"
        )
    return "\n".join(lines)


def _execute_single_task_episode(
    *,
    arm_name: str,
    task: OuterTask,
    spec: CSBSpecRecord,
    bundle: HarnessBundle,
    workdir: Path,
    log_dir: Path,
    tag: str,
    model: str,
    profile: str,
    reasoning_effort: str,
    extra_context: str = "",
    compiled_context_chars: int = 0,
    loaded_artifact_ids: Sequence[str] = (),
    mount_lib: bool = False,
    prose_skills_dir: Path | None = None,
    prose_skill_names: Sequence[str] = (),
    timeout_sec: int = 240,
) -> EpisodeOutcome:
    """Provision clean isolated workspace, run gpt-6.2-sol, grade deterministically, return EpisodeOutcome."""
    lib_dir = bundle.lib_dir if mount_lib else None
    avail_mods = bundle.list_lib_modules() if mount_lib else []
    ws = prepare_agent_workspace(
        task,
        spec,
        workdir,
        bundle_lib_dir=lib_dir,
        prose_skills_dir=prose_skills_dir,
    )
    assert_no_answer_leakage(ws, task, spec)

    prompt = build_solver_prompt(
        task,
        extra_context=extra_context,
        lib_dir=lib_dir,
        lib_modules=avail_mods,
        prose_skill_names=prose_skill_names,
    )
    run = run_codex_exec(
        prompt=prompt,
        workdir=ws,
        log_dir=log_dir,
        tag=tag,
        model=model,
        profile=profile,
        reasoning_effort=reasoning_effort,
        timeout_sec=timeout_sec,
    )

    if run.timed_out:
        grade = GradeResult(
            passed=False,
            primary_score=0.0,
            upstream_inline_parity=0.0,
            faults=("TIMEOUT",),
            privileged_feedback={
                "domain": spec.domain,
                "eval_type": spec.eval_type,
                "source": spec.source,
                "signature": f"{spec.domain}_timeout",
                "message": f"Solver timed out after {timeout_sec}s.",
                "code_sinkable": False,
            },
            secondary_metrics={"upstream_inline_parity": 0.0},
        )
    else:
        grade = grade_submission(task, spec, ws)

    used_libs = detect_used_lib_modules(ws, run.shell_commands, avail_mods) if mount_lib else []
    merged_artifacts = tuple(dict.fromkeys([*loaded_artifact_ids, *used_libs]))

    cost = EpisodeCost(
        oracle_calls=1,
        compute_sec=round(run.wall_sec, 3),
        wall_sec=round(run.wall_sec, 3),
        input_tokens=run.input_tokens,
        output_tokens=run.output_tokens,
    )
    return EpisodeOutcome(
        task_id=task.task_id,
        gen_id=bundle.gen_id,
        bundle_digest=bundle.bundle_digest,
        passed=grade.passed,
        primary_score=grade.primary_score,
        higher_is_better=True,
        secondary_metrics=dict(grade.secondary_metrics),
        faults=grade.faults,
        cost=cost,
        artifacts_used=merged_artifacts,
        privileged_feedback=dict(grade.privileged_feedback),
        extra={
            "arm": arm_name,
            "domain": spec.domain,
            "eval_type": spec.eval_type,
            "source": spec.source,
            "csb_task_id": spec.csb_task_id,
            "compiled_context_chars": int(compiled_context_chars),
            "cached_input_tokens": run.cached_input_tokens,
            "reasoning_output_tokens": run.reasoning_output_tokens,
            "n_turns": run.n_turns,
            "shell_commands": len(run.shell_commands),
            "exit_code": run.exit_code,
            "timed_out": run.timed_out,
            "lib_modules_available": list(avail_mods),
            "lib_modules_used": list(used_libs),
            "recorded_at": _utc_now(),
        },
    )


def run_arm_cold_start(
    *,
    tasks: Sequence[OuterTask],
    spec_store: Mapping[str, CSBSpecRecord],
    anchor_ids: Sequence[str],
    arm_dir: Path,
    tmp_dir: Path,
    model: str,
    profile: str,
    reasoning_effort: str,
    timeout_sec: int,
) -> dict[str, Any]:
    """Arm 1 (`cold_start`): Fresh workspace, empty H_0, zero memory/skills/code lib."""
    arm_name = "cold_start"
    arm_dir.mkdir(parents=True, exist_ok=True)
    results_path = arm_dir / "results.jsonl"
    replay_path = arm_dir / "replay_results.jsonl"
    log_dir = arm_dir / "logs"

    h0 = create_empty_bundle(arm_dir / "outer_state", gen_id="gen_0000")
    existing = {r["task_id"]: r for r in load_jsonl(results_path)}

    for idx, task in enumerate(tasks, 1):
        if task.task_id in existing:
            continue
        print(f"[{arm_name}] ({idx}/{len(tasks)}) Running {task.task_id}...", flush=True)
        out = _execute_single_task_episode(
            arm_name=arm_name,
            task=task,
            spec=spec_store[task.task_id],
            bundle=h0,
            workdir=tmp_dir / arm_name / f"stream_{task.task_id}",
            log_dir=log_dir,
            tag=f"stream_{task.task_id}",
            model=model,
            profile=profile,
            reasoning_effort=reasoning_effort,
            timeout_sec=timeout_sec,
        )
        rec = out.to_dict()
        append_jsonl(results_path, rec)
        existing[task.task_id] = rec
        print(
            f"[{arm_name}] ({idx}/{len(tasks)}) {task.task_id}: pass={out.passed} score={out.primary_score:.3f} "
            f"wall={out.cost.wall_sec:.1f}s tok={out.cost.total_tokens}",
            flush=True,
        )

    # Empirical 6-anchor replay (reference consistency check under H_0)
    replay_existing = {r["task_id"]: r for r in load_jsonl(replay_path)}
    tasks_by_id = {t.task_id: t for t in tasks}
    for tid in anchor_ids:
        if tid in replay_existing or tid not in tasks_by_id:
            continue
        task = tasks_by_id[tid]
        print(f"[{arm_name}] [REPLAY] Running anchor {tid}...", flush=True)
        out = _execute_single_task_episode(
            arm_name=arm_name,
            task=task,
            spec=spec_store[tid],
            bundle=h0,
            workdir=tmp_dir / arm_name / f"replay_{tid}",
            log_dir=log_dir,
            tag=f"replay_{tid}",
            model=model,
            profile=profile,
            reasoning_effort=reasoning_effort,
            timeout_sec=timeout_sec,
        )
        rec = out.to_dict()
        append_jsonl(replay_path, rec)
        replay_existing[tid] = rec
        print(
            f"[{arm_name}] [REPLAY] {tid}: pass={out.passed} score={out.primary_score:.3f} wall={out.cost.wall_sec:.1f}s",
            flush=True,
        )

    return {
        "arm": arm_name,
        "stream_results": [existing[t.task_id] for t in tasks],
        "replay_results": [replay_existing[tid] for tid in anchor_ids if tid in replay_existing],
        "extra_costs": [],
        "final_context_chars": 0,
        "final_skill_count": 0,
        "final_lib_modules": [],
        "adopted_mutations": 0,
        "rejected_mutations": 0,
    }


def run_arm_icl(
    *,
    tasks: Sequence[OuterTask],
    spec_store: Mapping[str, CSBSpecRecord],
    anchor_ids: Sequence[str],
    arm_dir: Path,
    tmp_dir: Path,
    model: str,
    profile: str,
    reasoning_effort: str,
    timeout_sec: int,
    k_window: int = 4,
) -> dict[str, Any]:
    """Arm 2 (`icl_recent_feedback`): Direct ICL sliding window (K=4) of completed outcomes."""
    arm_name = "icl_recent_feedback"
    arm_dir.mkdir(parents=True, exist_ok=True)
    results_path = arm_dir / "results.jsonl"
    replay_path = arm_dir / "replay_results.jsonl"
    log_dir = arm_dir / "logs"

    h0 = create_empty_bundle(arm_dir / "outer_state", gen_id="gen_0000")
    existing = {r["task_id"]: r for r in load_jsonl(results_path)}
    ordered_completed: list[dict[str, Any]] = [existing[t.task_id] for t in tasks if t.task_id in existing]

    for idx, task in enumerate(tasks, 1):
        if task.task_id in existing:
            continue
        icl_ctx = _format_icl_context(ordered_completed, k=k_window)
        print(f"[{arm_name}] ({idx}/{len(tasks)}) Running {task.task_id} (icl_chars={len(icl_ctx)})...", flush=True)
        out = _execute_single_task_episode(
            arm_name=arm_name,
            task=task,
            spec=spec_store[task.task_id],
            bundle=h0,
            workdir=tmp_dir / arm_name / f"stream_{task.task_id}",
            log_dir=log_dir,
            tag=f"stream_{task.task_id}",
            model=model,
            profile=profile,
            reasoning_effort=reasoning_effort,
            extra_context=icl_ctx,
            compiled_context_chars=len(icl_ctx),
            loaded_artifact_ids=(f"icl_window:k{k_window}",) if icl_ctx else (),
            timeout_sec=timeout_sec,
        )
        # Distinguish bundle_digest tag so FWT recognizes ICL state != cold start
        out = EpisodeOutcome(
            **{
                **{f: getattr(out, f) for f in (
                    "task_id", "gen_id", "passed", "primary_score", "higher_is_better",
                    "secondary_metrics", "faults", "cost", "artifacts_used",
                    "privileged_feedback", "extra",
                )},
                "bundle_digest": f"icl_k{k_window}_step{idx:02d}",
            }
        )
        rec = out.to_dict()
        append_jsonl(results_path, rec)
        existing[task.task_id] = rec
        ordered_completed.append(rec)
        print(
            f"[{arm_name}] ({idx}/{len(tasks)}) {task.task_id}: pass={out.passed} score={out.primary_score:.3f} "
            f"wall={out.cost.wall_sec:.1f}s tok={out.cost.total_tokens}",
            flush=True,
        )

    # Empirical 6-anchor replay under final ICL sliding window (last K=4 tasks)
    final_icl_ctx = _format_icl_context(ordered_completed, k=k_window)
    replay_existing = {r["task_id"]: r for r in load_jsonl(replay_path)}
    tasks_by_id = {t.task_id: t for t in tasks}
    for tid in anchor_ids:
        if tid in replay_existing or tid not in tasks_by_id:
            continue
        task = tasks_by_id[tid]
        print(f"[{arm_name}] [REPLAY] Running anchor {tid}...", flush=True)
        out = _execute_single_task_episode(
            arm_name=arm_name,
            task=task,
            spec=spec_store[tid],
            bundle=h0,
            workdir=tmp_dir / arm_name / f"replay_{tid}",
            log_dir=log_dir,
            tag=f"replay_{tid}",
            model=model,
            profile=profile,
            reasoning_effort=reasoning_effort,
            extra_context=final_icl_ctx,
            compiled_context_chars=len(final_icl_ctx),
            loaded_artifact_ids=(f"icl_window:k{k_window}",) if final_icl_ctx else (),
            timeout_sec=timeout_sec,
        )
        out = EpisodeOutcome(
            **{
                **{f: getattr(out, f) for f in (
                    "task_id", "gen_id", "passed", "primary_score", "higher_is_better",
                    "secondary_metrics", "faults", "cost", "artifacts_used",
                    "privileged_feedback", "extra",
                )},
                "bundle_digest": f"icl_k{k_window}_final",
            }
        )
        rec = out.to_dict()
        append_jsonl(replay_path, rec)
        replay_existing[tid] = rec
        print(
            f"[{arm_name}] [REPLAY] {tid}: pass={out.passed} score={out.primary_score:.3f} wall={out.cost.wall_sec:.1f}s",
            flush=True,
        )

    return {
        "arm": arm_name,
        "stream_results": [existing[t.task_id] for t in tasks],
        "replay_results": [replay_existing[tid] for tid in anchor_ids if tid in replay_existing],
        "extra_costs": [],
        "final_context_chars": len(final_icl_ctx),
        "final_skill_count": 0,
        "final_lib_modules": [],
        "adopted_mutations": 0,
        "rejected_mutations": 0,
    }


def run_arm_text_skill_lib(
    *,
    tasks: Sequence[OuterTask],
    spec_store: Mapping[str, CSBSpecRecord],
    anchor_ids: Sequence[str],
    arm_dir: Path,
    tmp_dir: Path,
    model: str,
    profile: str,
    reasoning_effort: str,
    timeout_sec: int,
) -> dict[str, Any]:
    """Arm 3 (`text_only_skill_lib`): Uncapped prose skills/*.md updated after each task."""
    arm_name = "text_only_skill_lib"
    arm_dir.mkdir(parents=True, exist_ok=True)
    skills_dir = arm_dir / "skills"
    skills_dir.mkdir(parents=True, exist_ok=True)
    results_path = arm_dir / "results.jsonl"
    replay_path = arm_dir / "replay_results.jsonl"
    reflect_costs_path = arm_dir / "reflection_costs.jsonl"
    log_dir = arm_dir / "logs"

    h0 = create_empty_bundle(arm_dir / "outer_state", gen_id="gen_0000")
    existing = {r["task_id"]: r for r in load_jsonl(results_path)}
    reflect_costs = load_jsonl(reflect_costs_path)

    for idx, task in enumerate(tasks, 1):
        if task.task_id in existing:
            continue
        skill_ctx, skill_names, disk_chars = _load_prose_skills_context(skills_dir)
        print(
            f"[{arm_name}] ({idx}/{len(tasks)}) Running {task.task_id} "
            f"(skills={len(skill_names)}, chars={disk_chars})...",
            flush=True,
        )
        out = _execute_single_task_episode(
            arm_name=arm_name,
            task=task,
            spec=spec_store[task.task_id],
            bundle=h0,
            workdir=tmp_dir / arm_name / f"stream_{task.task_id}",
            log_dir=log_dir,
            tag=f"stream_{task.task_id}",
            model=model,
            profile=profile,
            reasoning_effort=reasoning_effort,
            extra_context=skill_ctx,
            compiled_context_chars=disk_chars,
            loaded_artifact_ids=tuple(f"skill:{n}" for n in skill_names),
            prose_skills_dir=skills_dir,
            prose_skill_names=skill_names,
            timeout_sec=timeout_sec,
        )
        out_extra = {**out.extra, "prose_skill_count": len(skill_names), "prose_disk_chars": disk_chars}
        out = EpisodeOutcome(
            **{
                **{f: getattr(out, f) for f in (
                    "task_id", "gen_id", "passed", "primary_score", "higher_is_better",
                    "secondary_metrics", "faults", "cost", "artifacts_used", "privileged_feedback",
                )},
                "bundle_digest": f"prose_skills_step{idx:02d}_n{len(skill_names)}",
                "extra": out_extra,
            }
        )
        rec = out.to_dict()
        append_jsonl(results_path, rec)
        existing[task.task_id] = rec
        print(
            f"[{arm_name}] ({idx}/{len(tasks)}) {task.task_id}: pass={out.passed} score={out.primary_score:.3f} "
            f"wall={out.cost.wall_sec:.1f}s tok={out.cost.total_tokens}",
            flush=True,
        )

        # Turn 3 reflection: gpt-6.2-sol updates Markdown skills unconditionally (billed honestly!)
        rcost = _run_prose_skill_reflection(
            skills_dir=skills_dir,
            task=task,
            outcome=out,
            log_dir=log_dir,
            scratch_root=tmp_dir / arm_name / "reflect_scratch",
            model=model,
            profile=profile,
            reasoning_effort=reasoning_effort,
        )
        rc_rec = {"task_id": task.task_id, "cost": rcost.to_dict(), "recorded_at": _utc_now()}
        append_jsonl(reflect_costs_path, rc_rec)
        reflect_costs.append(rc_rec)

    # Empirical 6-anchor replay under final evolved prose skills/
    final_ctx, final_names, final_disk_chars = _load_prose_skills_context(skills_dir)
    replay_existing = {r["task_id"]: r for r in load_jsonl(replay_path)}
    tasks_by_id = {t.task_id: t for t in tasks}
    for tid in anchor_ids:
        if tid in replay_existing or tid not in tasks_by_id:
            continue
        task = tasks_by_id[tid]
        print(f"[{arm_name}] [REPLAY] Running anchor {tid} (skills={len(final_names)}, chars={final_disk_chars})...", flush=True)
        out = _execute_single_task_episode(
            arm_name=arm_name,
            task=task,
            spec=spec_store[tid],
            bundle=h0,
            workdir=tmp_dir / arm_name / f"replay_{tid}",
            log_dir=log_dir,
            tag=f"replay_{tid}",
            model=model,
            profile=profile,
            reasoning_effort=reasoning_effort,
            extra_context=final_ctx,
            compiled_context_chars=final_disk_chars,
            loaded_artifact_ids=tuple(f"skill:{n}" for n in final_names),
            prose_skills_dir=skills_dir,
            prose_skill_names=final_names,
            timeout_sec=timeout_sec,
        )
        out = EpisodeOutcome(
            **{
                **{f: getattr(out, f) for f in (
                    "task_id", "gen_id", "passed", "primary_score", "higher_is_better",
                    "secondary_metrics", "faults", "cost", "artifacts_used", "privileged_feedback",
                )},
                "bundle_digest": f"prose_skills_final_n{len(final_names)}",
                "extra": {**out.extra, "prose_skill_count": len(final_names), "prose_disk_chars": final_disk_chars},
            }
        )
        rec = out.to_dict()
        append_jsonl(replay_path, rec)
        replay_existing[tid] = rec
        print(
            f"[{arm_name}] [REPLAY] {tid}: pass={out.passed} score={out.primary_score:.3f} wall={out.cost.wall_sec:.1f}s",
            flush=True,
        )

    return {
        "arm": arm_name,
        "stream_results": [existing[t.task_id] for t in tasks],
        "replay_results": [replay_existing[tid] for tid in anchor_ids if tid in replay_existing],
        "extra_costs": [r["cost"] for r in reflect_costs],
        "final_context_chars": final_disk_chars,
        "final_skill_count": len(final_names),
        "final_skill_names": final_names,
        "final_lib_modules": [],
        "adopted_mutations": len(reflect_costs),
        "rejected_mutations": 0,
    }


def run_arm_metron_outer(
    *,
    tasks: Sequence[OuterTask],
    spec_store: Mapping[str, CSBSpecRecord],
    anchor_ids: Sequence[str],
    arm_dir: Path,
    tmp_dir: Path,
    model: str,
    profile: str,
    reasoning_effort: str,
    timeout_sec: int,
    consolidate_every: int = 4,
) -> dict[str, Any]:
    """Arm 4 (`metron_outer_harness`): True Metron v0.5 Two-Substrate Outer-Harness."""
    arm_name = "metron_outer_harness"
    arm_dir.mkdir(parents=True, exist_ok=True)
    outer_root = arm_dir / "outer_engine"
    results_path = arm_dir / "results.jsonl"
    replay_path = arm_dir / "replay_results.jsonl"
    evo_costs_path = arm_dir / "evolution_costs.jsonl"
    log_dir = arm_dir / "logs"

    existing = {r["task_id"]: r for r in load_jsonl(results_path)}
    evo_cost_rows = load_jsonl(evo_costs_path)

    # Track already-solved outcomes for regression gating and Meta-Evolver history (PAST tasks ONLY!)
    solved_by_domain: dict[str, list[tuple[OuterTask, EpisodeOutcome]]] = {}
    history_summaries: list[dict[str, Any]] = []
    # Exact (task_id, bundle_digest) cache ONLY for avoiding redundant re-runs of already-executed base anchor
    executed_cache: dict[tuple[str, str], EpisodeOutcome] = {}
    bypass_cache_flag = {"bypass": False}

    tasks_by_id = {t.task_id: t for t in tasks}
    for t in tasks:
        if t.task_id in existing:
            o = outcome_from_dict(existing[t.task_id])
            executed_cache[(o.task_id, o.bundle_digest)] = o
            if o.passed:
                solved_by_domain.setdefault(t.domain, []).append((t, o))
            history_summaries.append(
                {
                    "task_id": o.task_id,
                    "domain": t.domain,
                    "eval_type": t.metadata.get("eval_type"),
                    "source": t.metadata.get("source"),
                    "passed": o.passed,
                    "score": o.primary_score,
                    "faults": list(o.faults),
                    "wall_sec": o.cost.wall_sec,
                    "tokens": o.cost.total_tokens,
                    "artifacts_used": list(o.artifacts_used),
                    "message": str(o.privileged_feedback.get("message", ""))[:300],
                }
            )

    call_seq = {"n": 0}

    def solver_fn(
        task: OuterTask,
        compiled: Any,
        bundle: HarnessBundle,
        workdir: Path,
    ) -> dict[str, Any]:
        cache_key = (task.task_id, bundle.bundle_digest)
        if not bypass_cache_flag["bypass"] and cache_key in executed_cache:
            cached = executed_cache[cache_key]
            # Zero cost mirror because this exact (task, bundle_digest) was already billed!
            return {"__cached_outcome__": EpisodeOutcome(
                task_id=cached.task_id,
                gen_id=cached.gen_id,
                bundle_digest=cached.bundle_digest,
                passed=cached.passed,
                primary_score=cached.primary_score,
                higher_is_better=cached.higher_is_better,
                secondary_metrics=dict(cached.secondary_metrics),
                faults=cached.faults,
                cost=EpisodeCost(),
                artifacts_used=cached.artifacts_used,
                privileged_feedback=dict(cached.privileged_feedback),
                extra={**cached.extra, "reused_exact_digest_cache": True},
            )}

        call_seq["n"] += 1
        tag = f"ep{call_seq['n']:03d}_{bundle.gen_id}_{task.task_id}"
        ep_ws = tmp_dir / arm_name / tag
        outcome = _execute_single_task_episode(
            arm_name=arm_name,
            task=task,
            spec=spec_store[task.task_id],
            bundle=bundle,
            workdir=ep_ws,
            log_dir=log_dir,
            tag=tag,
            model=model,
            profile=profile,
            reasoning_effort=reasoning_effort,
            extra_context=compiled.rendered_prompt,
            compiled_context_chars=compiled.total_chars,
            loaded_artifact_ids=compiled.loaded_artifact_ids,
            mount_lib=True,
            timeout_sec=timeout_sec,
        )
        executed_cache[cache_key] = outcome
        return {"__direct_outcome__": outcome}

    def verifier_fn(task: OuterTask, solver_out: dict[str, Any]) -> EpisodeOutcome:
        if "__cached_outcome__" in solver_out:
            return solver_out["__cached_outcome__"]
        return solver_out["__direct_outcome__"]

    env = GenericStreamTaskEnv(
        verifier_fn=verifier_fn,
        solver_fn=solver_fn,
        max_triggers=3,
        max_episodic=5,
    )
    meta_proposer_impl = LiveCodexMetaProposer(
        scratch_root=tmp_dir / arm_name / "meta_scratch",
        log_dir=log_dir,
        history_fn=lambda: history_summaries,
        model=model,
        profile=profile,
        reasoning_effort=reasoning_effort,
    )
    wrapped_proposer = CallableMetaProposer(
        fn=meta_proposer_impl.propose,
        cost_fn=lambda _b, _d: meta_proposer_impl.last_proposal_cost,
    )
    budget = RegressionBudget(max_pass_forgetting=0.0, max_score_forgetting=0.02)
    engine = OuterHarnessEngine(
        env=env,
        root_dir=outer_root,
        proposer=wrapped_proposer,
        regression_budget=budget,
        sdpo_export_path=arm_dir / "sdpo_privileged_feedback.jsonl",
        max_always_chars=DEFAULT_MAX_ALWAYS_CHARS,
    )

    if engine.active_pointer_path.is_file():
        current_bundle = engine.load_active_bundle()
        # Resume step & gen counters cleanly from existing history/bundles
        hist_rows = load_jsonl(engine.evolution_history_path)
        engine._step_counter = len(hist_rows)
        gen_nums = []
        if (outer_root / "bundles").is_dir():
            for d in (outer_root / "bundles").iterdir():
                m = re.match(r"gen_(\d+)_", d.name)
                if m:
                    gen_nums.append(int(m.group(1)))
        engine._gen_counter = max(gen_nums, default=0)
    else:
        current_bundle = engine.initialize_empty_bundle()

    recent_outcomes: list[EpisodeOutcome] = [
        outcome_from_dict(existing[t.task_id]) for t in tasks if t.task_id in existing
    ]

    for idx, task in enumerate(tasks, 1):
        if task.task_id in existing:
            continue

        # Select 1 most recent solved anchor from the same domain (for fast strict FGT == 0 gate)
        dom_solved = solved_by_domain.get(task.domain, [])
        anchors = [dom_solved[-1][0]] if dom_solved else []

        print(
            f"[{arm_name}] ({idx}/{len(tasks)}) Running {task.task_id} under {current_bundle.gen_id} "
            f"(libs={current_bundle.list_lib_modules()}, triggers={len(current_bundle.load_triggers())})...",
            flush=True,
        )

        # Run real OuterHarnessEngine.evolve_step on this unseen task!
        step_res = engine.evolve_step(
            current_bundle,
            train_tasks=[task],
            validation_tasks=[task],
            regression_anchor_tasks=anchors,
        )
        # First-encounter zero-shot outcome (pre-evolution, honest FWT!)
        first_out = step_res.train_outcomes[task.task_id]
        rec = first_out.to_dict()
        append_jsonl(results_path, rec)
        existing[task.task_id] = rec
        recent_outcomes.append(first_out)

        if first_out.passed:
            solved_by_domain.setdefault(task.domain, []).append((task, first_out))
        elif step_res.adopted and task.task_id in step_res.cand_val_outcomes and step_res.cand_val_outcomes[task.task_id].passed:
            solved_by_domain.setdefault(task.domain, []).append((task, step_res.cand_val_outcomes[task.task_id]))

        history_summaries.append(
            {
                "task_id": first_out.task_id,
                "domain": task.domain,
                "eval_type": task.metadata.get("eval_type"),
                "source": task.metadata.get("source"),
                "passed": first_out.passed,
                "score": first_out.primary_score,
                "faults": list(first_out.faults),
                "wall_sec": first_out.cost.wall_sec,
                "tokens": first_out.cost.total_tokens,
                "artifacts_used": list(first_out.artifacts_used),
                "message": str(first_out.privileged_feedback.get("message", ""))[:300],
            }
        )

        # Record evolution overhead cost (step_cost minus first_out.cost so nothing is double-counted!)
        overhead = EpisodeCost(
            oracle_calls=max(0, step_res.step_cost.oracle_calls - first_out.cost.oracle_calls),
            compute_sec=max(0.0, step_res.step_cost.compute_sec - first_out.cost.compute_sec),
            wall_sec=max(0.0, step_res.step_cost.wall_sec - first_out.cost.wall_sec),
            input_tokens=max(0, step_res.step_cost.input_tokens - first_out.cost.input_tokens),
            output_tokens=max(0, step_res.step_cost.output_tokens - first_out.cost.output_tokens),
            meta_evolver_tokens=step_res.step_cost.meta_evolver_tokens,
        )
        if overhead.total_tokens > 0 or overhead.wall_sec > 0.0:
            evo_row = {
                "kind": "reactive_evolve_step",
                "task_id": task.task_id,
                "step_index": step_res.step_index,
                "adopted": step_res.adopted,
                "reason": step_res.reason,
                "mutation_axis": step_res.mutation.mutation_axis if step_res.mutation else None,
                "mutation_target": step_res.mutation.mutation_target if step_res.mutation else None,
                "cost": overhead.to_dict(),
                "recorded_at": _utc_now(),
            }
            append_jsonl(evo_costs_path, evo_row)
            evo_cost_rows.append(evo_row)

        current_bundle = step_res.active_bundle
        print(
            f"[{arm_name}] ({idx}/{len(tasks)}) {task.task_id}: pass={first_out.passed} score={first_out.primary_score:.3f} "
            f"route={step_res.diagnosis.dominant_route} adopted={step_res.adopted} ({step_res.reason}) -> {current_bundle.gen_id}",
            flush=True,
        )

        # Periodic Metrological Consolidation & Code-Sinking Checkpoint (every consolidate_every tasks)
        if consolidate_every > 0 and idx % consolidate_every == 0:
            window_outcomes = recent_outcomes[-consolidate_every:]
            win_diag = diagnose(
                current_bundle,
                window_outcomes,
                min_unused_triggers_for_prune=2,
                min_recurrence=2,
            )
            cons_axes: tuple[str, ...] = win_diag.allowed_axes
            cons_diag = win_diag
            proactive_sink = False

            # If healthy over window, allow proactive Two-Substrate consolidation (code_lib / context_trigger)
            # to crystallize reusable deterministic helpers for solved computational workflows!
            if not cons_axes:
                dom_libs = current_bundle.list_lib_modules()
                has_comp_tasks = any(
                    o.extra.get("eval_type") in ("programmatic", "numeric")
                    or o.extra.get("domain") in ("finance", "math")
                    for o in window_outcomes
                )
                if has_comp_tasks and len(dom_libs) < 6:
                    proactive_sink = True
                    # Check if episodic/trigger context exists to allow atomic metabolism_sink too
                    cand_axes = ["code_lib", "context_trigger"]
                    if current_bundle.context_total_chars() > 0:
                        cand_axes.insert(0, "metabolism_sink")
                    cons_axes = tuple(cand_axes)
                    cons_diag = BottleneckDiagnosis(
                        dominant_route="proactive_consolidation",
                        reason=(
                            f"Periodic consolidation after task {idx} ({task.domain}): crystallize ONE reusable "
                            f"verified deterministic Python helper (`code_lib` / `metabolism_sink`) or selective "
                            f"`context_trigger` from the completed {task.domain} window if warranted."
                        ),
                        fault_counts=win_diag.fault_counts,
                        recurring_signatures=win_diag.recurring_signatures,
                        unused_triggers=win_diag.unused_triggers,
                        zombie_tools=win_diag.zombie_tools,
                        always_utilization_ratio=win_diag.always_utilization_ratio,
                        evidence_task_ids=tuple(o.task_id for o in window_outcomes),
                        recommended_axis=cand_axes[0],
                        allowed_axes=cons_axes,
                        episode_window_size=len(window_outcomes),
                    )

            if cons_axes:
                print(
                    f"[{arm_name}] [CONSOLIDATE@{idx}] route={cons_diag.dominant_route} allowed={list(cons_axes)}...",
                    flush=True,
                )
                failed_muts = engine.load_failed_mutations()
                mut = wrapped_proposer.propose(current_bundle, cons_diag, failed_muts, cons_axes)
                cons_cost = wrapped_proposer.last_proposal_cost
                engine._step_counter += 1
                cstep = engine._step_counter

                if mut is not None:
                    adopted_cons = False
                    cons_reason = ""
                    cand_bundle: HarnessBundle | None = None
                    reg_viols: list[str] = []

                    if mut.mutation_axis not in cons_axes:
                        cons_reason = f"disallowed_consolidation_axis:{mut.mutation_axis}"
                    else:
                        try:
                            cand_bundle = apply_mutation(
                                current_bundle, mut, engine.root_dir, gen_id=engine._next_gen_id()
                            )
                        except ValueError as exc:
                            cons_reason = f"mutation_invariant_violation: {exc}"

                    if cand_bundle is not None:
                        # Mandatory live historical regression gate (`FGT == 0`) on domain anchor!
                        dom_anchors = solved_by_domain.get(task.domain, [])
                        gate_tasks = [dom_anchors[-1][0]] if dom_anchors else [task]
                        base_gate_out: dict[str, EpisodeOutcome] = {}
                        cand_gate_out: dict[str, EpisodeOutcome] = {}
                        for gt in gate_tasks:
                            # Use recorded base outcome if already solved under current_bundle, else run base
                            if (gt.task_id, current_bundle.bundle_digest) in executed_cache:
                                base_gate_out[gt.task_id] = executed_cache[(gt.task_id, current_bundle.bundle_digest)]
                            else:
                                bo = engine._run_episode(gt, current_bundle, f"cons{cstep:03d}_banch")
                                base_gate_out[gt.task_id] = bo
                                cons_cost = cons_cost + bo.cost
                            co = engine._run_episode(gt, cand_bundle, f"cons{cstep:03d}_canch")
                            cand_gate_out[gt.task_id] = co
                            cons_cost = cons_cost + co.cost

                        gate_ok, reg_viols, pass_fgt, score_fgt = check_regression_gate(
                            base_gate_out, cand_gate_out, budget
                        )
                        ctx_shrunk = cand_bundle.context_total_chars() < current_bundle.context_total_chars()
                        trig_shrunk = len(cand_bundle.load_triggers()) < len(current_bundle.load_triggers())
                        base_u = sum(cost_units(o.cost) for o in base_gate_out.values())
                        cand_u = sum(cost_units(o.cost) for o in cand_gate_out.values())
                        cost_better = cand_u < base_u

                        if not gate_ok:
                            cons_reason = f"consolidation_regression_violated: {'; '.join(reg_viols)}"
                        elif mut.mutation_axis == "metabolism_prune" and (ctx_shrunk or trig_shrunk):
                            adopted_cons = True
                            cons_reason = f"adopted_metabolism_prune (ctx {current_bundle.context_total_chars()}->{cand_bundle.context_total_chars()})"
                        elif mut.mutation_axis == "metabolism_sink" and ctx_shrunk:
                            adopted_cons = True
                            cons_reason = f"adopted_metabolism_sink_verified (ctx {current_bundle.context_total_chars()}->{cand_bundle.context_total_chars()}, FGT=0)"
                        elif proactive_sink and mut.mutation_axis in ("code_lib", "context_trigger"):
                            adopted_cons = True
                            cons_reason = (
                                f"adopted_proactive_{mut.mutation_axis}_verified "
                                f"(FGT={pass_fgt:.4f}, cost_improved={cost_better})"
                            )
                        elif cost_better:
                            adopted_cons = True
                            cons_reason = f"adopted_consolidation_cost_gain (FGT={pass_fgt:.4f})"
                        else:
                            cons_reason = "no_consolidation_gain"

                    prev_gen_id = current_bundle.gen_id
                    if adopted_cons and cand_bundle is not None:
                        current_bundle = cand_bundle
                        engine._persist_active_bundle(cand_bundle)
                    else:
                        engine._log_failed_mutation(
                            step_index=cstep,
                            base_bundle=current_bundle,
                            candidate_bundle=cand_bundle,
                            mutation=mut,
                            reason=cons_reason,
                            regression_violations=reg_viols,
                        )

                    # Log to evolution_history.jsonl and evolution_costs.jsonl
                    append_jsonl(
                        engine.evolution_history_path,
                        {
                            "step_index": cstep,
                            "base_gen_id": prev_gen_id,
                            "candidate_gen_id": cand_bundle.gen_id if cand_bundle is not None else None,
                            "active_bundle_digest": current_bundle.bundle_digest,
                            "dominant_route": cons_diag.dominant_route,
                            "mutation_axis": mut.mutation_axis,
                            "mutation_target": mut.mutation_target,
                            "adopted": adopted_cons,
                            "reason": cons_reason,
                            "regression_violations": reg_viols,
                            "step_cost": cons_cost.to_dict(),
                            "recorded_at": _utc_now(),
                        },
                    )
                    evo_row = {
                        "kind": "periodic_consolidation",
                        "task_id": task.task_id,
                        "step_index": cstep,
                        "adopted": adopted_cons,
                        "reason": cons_reason,
                        "mutation_axis": mut.mutation_axis,
                        "mutation_target": mut.mutation_target,
                        "cost": cons_cost.to_dict(),
                        "recorded_at": _utc_now(),
                    }
                    append_jsonl(evo_costs_path, evo_row)
                    evo_cost_rows.append(evo_row)
                    print(
                        f"[{arm_name}] [CONSOLIDATE@{idx}] {mut.mutation_axis}:{mut.mutation_target} -> "
                        f"adopted={adopted_cons} ({cons_reason}) active={current_bundle.gen_id}",
                        flush=True,
                    )
                elif cons_cost.total_tokens > 0:
                    evo_row = {
                        "kind": "periodic_consolidation_noop",
                        "task_id": task.task_id,
                        "step_index": cstep,
                        "adopted": False,
                        "reason": "proposer_returned_none",
                        "mutation_axis": None,
                        "mutation_target": None,
                        "cost": cons_cost.to_dict(),
                        "recorded_at": _utc_now(),
                    }
                    append_jsonl(evo_costs_path, evo_row)
                    evo_cost_rows.append(evo_row)

    # Empirical 6-anchor replay under H_final (CACHE DISABLED — 100% fresh live episodes!)
    bypass_cache_flag["bypass"] = True
    replay_existing = {r["task_id"]: r for r in load_jsonl(replay_path)}
    for tid in anchor_ids:
        if tid in replay_existing or tid not in tasks_by_id:
            continue
        task = tasks_by_id[tid]
        print(
            f"[{arm_name}] [REPLAY] Running anchor {tid} under H_final={current_bundle.gen_id} "
            f"(libs={current_bundle.list_lib_modules()})...",
            flush=True,
        )
        out = engine._run_episode(task, current_bundle, f"final_replay_{tid}")
        if engine.sdpo_export_path is not None:
            compiled = env.get_compiled_context(tid, current_bundle.bundle_digest)
            export_sdpo_record(engine.sdpo_export_path, out, None, compiled)
        rec = out.to_dict()
        append_jsonl(replay_path, rec)
        replay_existing[tid] = rec
        print(
            f"[{arm_name}] [REPLAY] {tid}: pass={out.passed} score={out.primary_score:.3f} "
            f"wall={out.cost.wall_sec:.1f}s used={list(out.artifacts_used)}",
            flush=True,
        )

    hist_rows = load_jsonl(engine.evolution_history_path)
    failed_rows = engine.load_failed_mutations()
    adopted_count = sum(1 for h in hist_rows if h.get("adopted"))
    rejected_count = len(failed_rows)

    return {
        "arm": arm_name,
        "stream_results": [existing[t.task_id] for t in tasks],
        "replay_results": [replay_existing[tid] for tid in anchor_ids if tid in replay_existing],
        "extra_costs": [r["cost"] for r in evo_cost_rows],
        "final_gen_id": current_bundle.gen_id,
        "final_bundle_digest": current_bundle.bundle_digest,
        "final_context_chars": current_bundle.context_total_chars(),
        "final_always_chars": len(current_bundle.read_always()),
        "final_trigger_count": len(current_bundle.load_triggers()),
        "final_episodic_count": len(current_bundle.load_episodic()),
        "final_lib_modules": current_bundle.list_lib_modules(),
        "adopted_mutations": adopted_count,
        "rejected_mutations": rejected_count,
        "evolution_history": hist_rows,
        "failed_mutations": failed_rows,
        "sdpo_records": len(load_jsonl(arm_dir / "sdpo_privileged_feedback.jsonl")),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 8. Experiment Orchestration, Long-Horizon Metrics & Radically Honest Reporting
# ─────────────────────────────────────────────────────────────────────────────


def _summarize_arm_metrics(
    arm_data: dict[str, Any],
    cold_outcomes: Mapping[str, EpisodeOutcome],
    anchor_ids: Sequence[str],
) -> dict[str, Any]:
    stream_outs = [outcome_from_dict(r) for r in arm_data["stream_results"]]
    replay_outs = [outcome_from_dict(r) for r in arm_data["replay_results"]]
    extra_costs = [EpisodeCost.from_dict(c) for c in arm_data.get("extra_costs", [])]

    stream_by_id = {o.task_id: o for o in stream_outs}
    replay_by_id = {o.task_id: o for o in replay_outs}

    # Build exact eval_matrix for src/metron/outer/metrics.py:
    #   Row 0..N-1: sequential zero-shot stream outcomes
    #   Row N     : final state across all tasks (anchor tasks replaced by empirical H_final replay!)
    eval_matrix: list[dict[str, EpisodeOutcome]] = [{o.task_id: o} for o in stream_outs]
    final_row: dict[str, EpisodeOutcome] = {}
    for o in stream_outs:
        if o.task_id in replay_by_id:
            final_row[o.task_id] = replay_by_id[o.task_id]
        else:
            # Mirror without double-billing non-replayed stream outcomes
            final_row[o.task_id] = EpisodeOutcome(
                task_id=o.task_id,
                gen_id=o.gen_id,
                bundle_digest=o.bundle_digest,
                passed=o.passed,
                primary_score=o.primary_score,
                higher_is_better=o.higher_is_better,
                secondary_metrics=dict(o.secondary_metrics),
                faults=o.faults,
                cost=EpisodeCost(),
                artifacts_used=o.artifacts_used,
                privileged_feedback=dict(o.privileged_feedback),
                extra=dict(o.extra),
            )
    eval_matrix.append(final_row)

    lh_metrics: LongHorizonMetrics = compute_long_horizon_metrics(
        eval_matrix,
        cold_start_outcomes=cold_outcomes if arm_data["arm"] != "cold_start" else None,
        regression_budget=RegressionBudget(max_pass_forgetting=0.0, max_score_forgetting=0.02),
        extra_costs=extra_costs,
    )

    # Also compute explicit 6-anchor empirical replay FGT & BWT directly on the 6 anchors
    shared_anchors = [aid for aid in anchor_ids if aid in stream_by_id and aid in replay_by_id]
    if shared_anchors:
        a_step0 = {aid: stream_by_id[aid] for aid in shared_anchors}
        a_step1 = {aid: replay_by_id[aid] for aid in shared_anchors}
        anchor_lh = compute_long_horizon_metrics(
            [a_step0, a_step1],
            regression_budget=RegressionBudget(max_pass_forgetting=0.0, max_score_forgetting=0.02),
        )
        anchor_wall_ratios = [
            (stream_by_id[aid].cost.wall_sec - replay_by_id[aid].cost.wall_sec)
            / max(stream_by_id[aid].cost.wall_sec, 1e-6)
            for aid in shared_anchors
        ]
        anchor_tok_ratios = [
            (stream_by_id[aid].cost.total_tokens - replay_by_id[aid].cost.total_tokens)
            / max(float(stream_by_id[aid].cost.total_tokens), 1.0)
            for aid in shared_anchors
        ]
        anchor_replay_summary = {
            "n_anchors": len(shared_anchors),
            "anchor_ids": shared_anchors,
            "initial_pass_rate": sum(1.0 if stream_by_id[a].passed else 0.0 for a in shared_anchors) / len(shared_anchors),
            "replay_pass_rate": sum(1.0 if replay_by_id[a].passed else 0.0 for a in shared_anchors) / len(shared_anchors),
            "initial_avg_score": sum(stream_by_id[a].primary_score for a in shared_anchors) / len(shared_anchors),
            "replay_avg_score": sum(replay_by_id[a].primary_score for a in shared_anchors) / len(shared_anchors),
            "pass_forgetting_fgt": anchor_lh.pass_forgetting_fgt,
            "score_forgetting_fgt": anchor_lh.score_forgetting_fgt,
            "bwt_score": anchor_lh.bwt_score,
            "bwt_token_reduction": sum(anchor_tok_ratios) / len(anchor_tok_ratios),
            "bwt_wall_reduction": sum(anchor_wall_ratios) / len(anchor_wall_ratios),
            "per_anchor": [
                {
                    "task_id": aid,
                    "init_pass": stream_by_id[aid].passed,
                    "replay_pass": replay_by_id[aid].passed,
                    "init_score": stream_by_id[aid].primary_score,
                    "replay_score": replay_by_id[aid].primary_score,
                    "init_tokens": stream_by_id[aid].cost.total_tokens,
                    "replay_tokens": replay_by_id[aid].cost.total_tokens,
                    "init_wall_sec": stream_by_id[aid].cost.wall_sec,
                    "replay_wall_sec": replay_by_id[aid].cost.wall_sec,
                    "replay_artifacts": list(replay_by_id[aid].artifacts_used),
                }
                for aid in shared_anchors
            ],
        }
    else:
        anchor_replay_summary = {"n_anchors": 0}

    # Per-domain & eval_type stream breakdowns (zero-shot first encounter)
    def _slice_stats(outs: list[EpisodeOutcome]) -> dict[str, Any]:
        if not outs:
            return {"n": 0, "pass_rate": 0.0, "sympy_canonical": 0.0, "upstream_inline_parity": 0.0}
        return {
            "n": len(outs),
            "passed": sum(1 for o in outs if o.passed),
            "pass_rate": round(sum(1.0 if o.passed else 0.0 for o in outs) / len(outs), 4),
            "sympy_canonical": round(sum(o.primary_score for o in outs) / len(outs), 4),
            "upstream_inline_parity": round(
                sum(float(o.secondary_metrics.get("upstream_inline_parity", o.primary_score)) for o in outs) / len(outs),
                4,
            ),
            "avg_compiled_context_chars": round(
                sum(int(o.extra.get("compiled_context_chars", 0)) for o in outs) / len(outs), 1
            ),
            "avg_wall_sec": round(sum(o.cost.wall_sec for o in outs) / len(outs), 2),
        }

    fin_outs = [o for o in stream_outs if o.extra.get("domain") == "finance"]
    math_outs = [o for o in stream_outs if o.extra.get("domain") == "math"]
    by_eval_type: dict[str, dict[str, Any]] = {}
    for et in sorted({str(o.extra.get("eval_type", "")) for o in stream_outs}):
        by_eval_type[et] = _slice_stats([o for o in stream_outs if o.extra.get("eval_type") == et])

    # Exact token accounting split
    solver_in = sum(o.cost.input_tokens for o in stream_outs) + sum(o.cost.input_tokens for o in replay_outs)
    solver_out = sum(o.cost.output_tokens for o in stream_outs) + sum(o.cost.output_tokens for o in replay_outs)
    solver_wall = sum(o.cost.wall_sec for o in stream_outs) + sum(o.cost.wall_sec for o in replay_outs)
    meta_in = sum(c.input_tokens for c in extra_costs)
    meta_out = sum(c.output_tokens for c in extra_costs)
    meta_tok = sum(c.meta_evolver_tokens for c in extra_costs)
    meta_wall = sum(c.wall_sec for c in extra_costs)

    lib_usage_episodes = [
        o.task_id
        for o in [*stream_outs, *replay_outs]
        if any(a.startswith("code_lib:") for a in o.artifacts_used)
    ]

    return {
        "arm": arm_data["arm"],
        "stream_overall": _slice_stats(stream_outs),
        "finance_12": _slice_stats(fin_outs),
        "math_12": _slice_stats(math_outs),
        "by_eval_type": by_eval_type,
        "long_horizon_metrics": lh_metrics.to_dict(),
        "anchor_replay": anchor_replay_summary,
        "token_accounting": {
            "solver_input_tokens": solver_in,
            "solver_output_tokens": solver_out,
            "solver_total_tokens": solver_in + solver_out,
            "meta_evolver_tokens": meta_tok,
            "gate_eval_input_tokens": meta_in,
            "gate_eval_output_tokens": meta_out,
            "grand_total_tokens": solver_in + solver_out + meta_in + meta_out + meta_tok,
            "solver_wall_sec": round(solver_wall, 2),
            "meta_and_gate_wall_sec": round(meta_wall, 2),
            "grand_total_wall_sec": round(solver_wall + meta_wall, 2),
        },
        "harness_footprint": {
            "final_context_chars": arm_data.get("final_context_chars", 0),
            "final_always_chars": arm_data.get("final_always_chars", 0),
            "final_trigger_count": arm_data.get("final_trigger_count", 0),
            "final_episodic_count": arm_data.get("final_episodic_count", 0),
            "final_skill_count": arm_data.get("final_skill_count", 0),
            "final_lib_modules": arm_data.get("final_lib_modules", []),
            "lib_usage_episodes": lib_usage_episodes,
            "adopted_mutations": arm_data.get("adopted_mutations", 0),
            "rejected_mutations": arm_data.get("rejected_mutations", 0),
            "sdpo_records": arm_data.get("sdpo_records", 0),
        },
    }


def _render_summary_md(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# ContinualSkillBench Pilot-24 Live 4-Arm Controlled Experiment (`gpt-6.2-sol`)",
        "",
        f"- **Generated:** `{report['generated_at']}`",
        f"- **Backbone:** `{report['model']}` (profile `{report['profile']}`, reasoning `{report['reasoning_effort']}`)",
        f"- **Task Stream:** Pilot-24 (Finance-12 + Math-12, strictly sequential in dependency order per arm; 4 arms parallel)",
        f"- **Empirical Replay Anchors (6):** `{', '.join(report['anchor_ids'])}`",
        "",
        "## Upstream Verifier Forensic Notes (Transparent Dual-Scoring)",
        "1. **Math SymPy Bug in Upstream CSB (`math-100/tests/math_equiv.py:91`):** Upstream calls `sympy.sympify(..., transformations=...)`, which raises `TypeError` in SymPy (`parse_expr` accepts `transformations`, not `sympify`), causing upstream `sympy_equivalent` to return `False`. We report BOTH **`sympy_canonical`** (proper `parse_expr` + `\\pm` root-set equivalence) AND **`upstream_inline_parity`** (verbatim `sequential_subtask_judge.py` `_norm`/`_num`).",
        "2. **Truncated MathCode Specs in Upstream `math-100/environment/tasks_spec.json`:** `T065` (`\\frac{7`), `T066` (`\\frac{6`), and `T067` (`p = \\frac{1`) were truncated by an upstream non-nested `\\boxed{...}` regex (explaining the 9/12 = 0.750 ceiling in arXiv:2608.03874 Table 1). `sympy_canonical` repairs T065 to `\\frac{7}{11}` while `upstream_inline_parity` evaluates against the verbatim raw spec.",
        "",
        "## Headline 4-Arm Results (Zero-Shot Stream + Empirical 6-Anchor Replay)",
        "",
        "| Arm | Stream Overall (`sympy_canonical`) | Stream Overall (`upstream_parity`) | Finance-12 | Math-12 (`sympy` / `upstream`) | Anchor FGT (Pass) | Anchor BWT (Score / TokΔ / WallΔ) | FWT (Score / Pass) | Cumulative CPG | Final Context Chars | `code/lib/` Mods | Adopted / Rejected | Grand Total Tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm_name in ALL_ARMS:
        s = report["arms"].get(arm_name)
        if not s:
            continue
        ov = s["stream_overall"]
        fin = s["finance_12"]
        mth = s["math_12"]
        lh = s["long_horizon_metrics"]
        ar = s["anchor_replay"]
        tok = s["token_accounting"]
        fp = s["harness_footprint"]
        bwt_str = (
            f"{ar.get('bwt_score', 0.0):+.3f} / {ar.get('bwt_token_reduction', 0.0):+.1%} / {ar.get('bwt_wall_reduction', 0.0):+.1%}"
            if ar.get("n_anchors")
            else "n/a"
        )
        lines.append(
            f"| **{arm_name}** "
            f"| {ov['sympy_canonical']:.3f} ({ov['passed']}/{ov['n']}) "
            f"| {ov['upstream_inline_parity']:.3f} "
            f"| {fin['sympy_canonical']:.3f} ({fin['passed']}/{fin['n']}) "
            f"| {mth['sympy_canonical']:.3f} ({mth['passed']}/{mth['n']}) / {mth['upstream_inline_parity']:.3f} "
            f"| {ar.get('pass_forgetting_fgt', 0.0):.3f} "
            f"| {bwt_str} "
            f"| {lh['fwt_score']:+.3f} / {lh['fwt_pass_gain']:+.3f} "
            f"| {lh['cumulative_cpg']:+.6f} "
            f"| {fp['final_context_chars']:,} "
            f"| {len(fp['final_lib_modules'])} ({', '.join(fp['final_lib_modules']) or 'none'}) "
            f"| {fp['adopted_mutations']} / {fp['rejected_mutations']} "
            f"| {tok['grand_total_tokens']:,} |"
        )

    lines.extend(["", "## Per-Task Matrix (Zero-Shot First Encounter)", ""])
    header = "| Task | Domain | Eval | " + " | ".join(a for a in ALL_ARMS if a in report["arms"]) + " |"
    sep = "|---|---|---|" + "|".join("---:" for a in ALL_ARMS if a in report["arms"]) + "|"
    lines.extend([header, sep])
    for tid in report["task_ids"]:
        row_cells = []
        dom = ""
        et = ""
        for arm_name in ALL_ARMS:
            if arm_name not in report["arms"]:
                continue
            r = report["per_task"][arm_name].get(tid)
            if r:
                dom = r.get("extra", {}).get("domain", dom)
                et = r.get("extra", {}).get("eval_type", et)
                mark = "PASS" if r["passed"] else "FAIL"
                row_cells.append(f"{mark} ({r['primary_score']:.2f}, {r['cost']['wall_sec']:.0f}s)")
            else:
                row_cells.append("—")
        lines.append(f"| `{tid}` | {dom} | {et} | " + " | ".join(row_cells) + " |")

    lines.extend(["", "## 6-Anchor Empirical Replay Breakdown (`H_final`)", ""])
    for arm_name in ALL_ARMS:
        s = report["arms"].get(arm_name)
        if not s or not s["anchor_replay"].get("per_anchor"):
            continue
        lines.append(f"### `{arm_name}`")
        lines.append("| Anchor | Init → Replay | Init → Replay Score | Init → Replay Tokens | Init → Replay Wall(s) | Artifacts Used |")
        lines.append("|---|---|---:|---:|---:|---|")
        for pa in s["anchor_replay"]["per_anchor"]:
            lines.append(
                f"| `{pa['task_id']}` "
                f"| {'PASS' if pa['init_pass'] else 'FAIL'} → {'PASS' if pa['replay_pass'] else 'FAIL'} "
                f"| {pa['init_score']:.2f} → {pa['replay_score']:.2f} "
                f"| {pa['init_tokens']:,} → {pa['replay_tokens']:,} "
                f"| {pa['init_wall_sec']:.1f} → {pa['replay_wall_sec']:.1f} "
                f"| {', '.join(pa['replay_artifacts']) or 'none'} |"
            )
        lines.append("")

    # Token & Wall Accounting Breakdown
    lines.extend(["## Full Token & Wall-Clock Accounting", ""])
    lines.append("| Arm | Solver Input | Solver Output | Meta-Evolver Tokens | Gate Eval Tokens | Grand Total Tokens | Solver Wall(s) | Meta+Gate Wall(s) | Total Wall(s) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm_name in ALL_ARMS:
        s = report["arms"].get(arm_name)
        if not s:
            continue
        tk = s["token_accounting"]
        lines.append(
            f"| **{arm_name}** | {tk['solver_input_tokens']:,} | {tk['solver_output_tokens']:,} "
            f"| {tk['meta_evolver_tokens']:,} | {tk['gate_eval_input_tokens'] + tk['gate_eval_output_tokens']:,} "
            f"| {tk['grand_total_tokens']:,} | {tk['solver_wall_sec']:.1f} | {tk['meta_and_gate_wall_sec']:.1f} | {tk['grand_total_wall_sec']:.1f} |"
        )

    return "\n".join(lines) + "\n"


def run_pilot24_experiment(
    *,
    out_dir: Path,
    tmp_dir: Path,
    arms: Sequence[str] = ALL_ARMS,
    model: str = DEFAULT_MODEL,
    profile: str = DEFAULT_PROFILE,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    timeout_sec: int = 240,
    consolidate_every: int = 4,
    tasks_override: Sequence[OuterTask] | None = None,
    spec_store_override: Mapping[str, CSBSpecRecord] | None = None,
    anchor_ids_override: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Execute the 4 matched arms in parallel (sequential dependency-ordered tasks per arm)."""
    if tasks_override is not None and spec_store_override is not None:
        tasks = list(tasks_override)
        spec_store = dict(spec_store_override)
        anchor_ids = list(anchor_ids_override or [t.task_id for t in tasks[:6]])
    else:
        tasks, spec_store = load_pilot24()
        anchor_ids = list(PILOT24_ANCHOR_IDS)

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    runners = {
        "cold_start": lambda: run_arm_cold_start(
            tasks=tasks,
            spec_store=spec_store,
            anchor_ids=anchor_ids,
            arm_dir=out_dir / "cold_start",
            tmp_dir=tmp_dir,
            model=model,
            profile=profile,
            reasoning_effort=reasoning_effort,
            timeout_sec=timeout_sec,
        ),
        "icl_recent_feedback": lambda: run_arm_icl(
            tasks=tasks,
            spec_store=spec_store,
            anchor_ids=anchor_ids,
            arm_dir=out_dir / "icl_recent_feedback",
            tmp_dir=tmp_dir,
            model=model,
            profile=profile,
            reasoning_effort=reasoning_effort,
            timeout_sec=timeout_sec,
        ),
        "text_only_skill_lib": lambda: run_arm_text_skill_lib(
            tasks=tasks,
            spec_store=spec_store,
            anchor_ids=anchor_ids,
            arm_dir=out_dir / "text_only_skill_lib",
            tmp_dir=tmp_dir,
            model=model,
            profile=profile,
            reasoning_effort=reasoning_effort,
            timeout_sec=timeout_sec,
        ),
        "metron_outer_harness": lambda: run_arm_metron_outer(
            tasks=tasks,
            spec_store=spec_store,
            anchor_ids=anchor_ids,
            arm_dir=out_dir / "metron_outer_harness",
            tmp_dir=tmp_dir,
            model=model,
            profile=profile,
            reasoning_effort=reasoning_effort,
            timeout_sec=timeout_sec,
            consolidate_every=consolidate_every,
        ),
    }

    selected_arms = [a for a in arms if a in runners]
    raw_arm_results: dict[str, dict[str, Any]] = {}
    t_start = time.monotonic()

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(selected_arms)) as pool:
        futs = {pool.submit(runners[a]): a for a in selected_arms}
        for fut in concurrent.futures.as_completed(futs):
            arm_name = futs[fut]
            raw_arm_results[arm_name] = fut.result()

    total_wall = time.monotonic() - t_start

    # Compute cold-start reference map for FWT & Cumulative CPG
    cold_outcomes: dict[str, EpisodeOutcome] = {}
    if "cold_start" in raw_arm_results:
        for r in raw_arm_results["cold_start"]["stream_results"]:
            o = outcome_from_dict(r)
            cold_outcomes[o.task_id] = o
    elif (out_dir / "cold_start" / "results.jsonl").is_file():
        for r in load_jsonl(out_dir / "cold_start" / "results.jsonl"):
            o = outcome_from_dict(r)
            cold_outcomes[o.task_id] = o

    arms_summary: dict[str, Any] = {}
    per_task: dict[str, dict[str, Any]] = {}
    for arm_name in selected_arms:
        arms_summary[arm_name] = _summarize_arm_metrics(
            raw_arm_results[arm_name], cold_outcomes, anchor_ids
        )
        per_task[arm_name] = {r["task_id"]: r for r in raw_arm_results[arm_name]["stream_results"]}

    report = {
        "generated_at": _utc_now(),
        "model": model,
        "profile": profile,
        "reasoning_effort": reasoning_effort,
        "experiment_wall_sec": round(total_wall, 2),
        "task_ids": [t.task_id for t in tasks],
        "anchor_ids": anchor_ids,
        "upstream_audit_notes": {
            "math_equiv_sympify_bug": "math-100/tests/math_equiv.py passes transformations= to sympy.sympify (TypeError); sympy_canonical uses sympy.parsing.sympy_parser.parse_expr.",
            "mathcode_truncated_specs": MATHCODE_TRUNCATED_ANSWER_REPAIRS,
        },
        "arms": arms_summary,
        "per_task": per_task,
        "metron_evolution_details": (
            {
                "final_gen_id": raw_arm_results["metron_outer_harness"].get("final_gen_id"),
                "final_bundle_digest": raw_arm_results["metron_outer_harness"].get("final_bundle_digest"),
                "final_lib_modules": raw_arm_results["metron_outer_harness"].get("final_lib_modules"),
                "evolution_history": raw_arm_results["metron_outer_harness"].get("evolution_history", []),
                "failed_mutations": raw_arm_results["metron_outer_harness"].get("failed_mutations", []),
            }
            if "metron_outer_harness" in raw_arm_results
            else {}
        ),
    }

    (out_dir / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out_dir / "summary.md").write_text(_render_summary_md(report), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="ContinualSkillBench Local Deterministic Adapter & 4-Arm Metron Experiment"
    )
    parser.add_argument("--pilot24", action="store_true", help="Select exact Pilot-24 (Finance-12 + Math-12).")
    parser.add_argument("--domain", type=str, default=None, help="Select single domain (finance, math, office, law, healthcare, science, or all_offline).")
    parser.add_argument("--include-science", action="store_true", help="Include bonus science-100 when --domain all_offline.")
    parser.add_argument("--limit", type=int, default=None, help="Optional per-domain task limit.")
    parser.add_argument("--list-only", action="store_true", help="Print selected tasks & dependency graph without calling any LLM.")
    parser.add_argument("--smoke-test", action="store_true", help="Run a quick gpt-6.2-sol smoke test.")
    parser.add_argument("--run", action="store_true", help="Run the live 4-arm controlled experiment.")
    parser.add_argument("--arms", nargs="+", default=list(ALL_ARMS), choices=list(ALL_ARMS), help="Subset of arms to execute.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--profile", type=str, default=DEFAULT_PROFILE)
    parser.add_argument("--reasoning-effort", type=str, default=DEFAULT_REASONING_EFFORT)
    parser.add_argument("--timeout-sec", type=int, default=450)
    parser.add_argument("--consolidate-every", type=int, default=4)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_ROOT / "pilot24_gpt62sol")
    parser.add_argument("--tmp-dir", type=Path, default=DEFAULT_TMP_ROOT)
    args = parser.parse_args(argv)

    if args.smoke_test:
        smoke_ws = args.tmp_dir / "cli_smoke"
        smoke_ws.mkdir(parents=True, exist_ok=True)
        res = run_codex_exec(
            prompt="Reply with exactly: SMOKE_OK_62SOL",
            workdir=smoke_ws,
            log_dir=args.tmp_dir / "cli_smoke_logs",
            tag="smoke",
            model=args.model,
            profile=args.profile,
            reasoning_effort=args.reasoning_effort,
            timeout_sec=60,
        )
        print(json.dumps(asdict(res), indent=2))
        return 0 if (res.exit_code == 0 and "SMOKE_OK_62SOL" in res.last_message) else 1

    if args.pilot24 or args.domain is None:
        tasks, spec_store = load_pilot24()
        anchor_ids = list(PILOT24_ANCHOR_IDS)
    elif args.domain == "all_offline":
        tasks, spec_store = load_offline_deterministic_slice(
            include_science=args.include_science, limit_per_domain=args.limit
        )
        anchor_ids = [t.task_id for t in tasks[:6]]
    else:
        tasks, spec_store = load_domain_tasks(args.domain, limit=args.limit)
        anchor_ids = [t.task_id for t in tasks[: min(6, len(tasks))]]

    if args.list_only or not args.run:
        print(f"Loaded {len(tasks)} strictly-acyclic tasks:")
        for t in tasks:
            print(
                f"  {t.task_id:15s} | dom={t.domain:10s} | eval={t.metadata['eval_type']:12s} "
                f"| src={t.metadata['source']:14s} | deps={list(t.dependencies)}"
            )
        return 0

    report = run_pilot24_experiment(
        out_dir=args.out_dir,
        tmp_dir=args.tmp_dir,
        arms=args.arms,
        model=args.model,
        profile=args.profile,
        reasoning_effort=args.reasoning_effort,
        timeout_sec=args.timeout_sec,
        consolidate_every=args.consolidate_every,
        tasks_override=tasks,
        spec_store_override=spec_store,
        anchor_ids_override=anchor_ids,
    )
    print(f"Completed experiment! Report written to {args.out_dir / 'report.json'}")
    print((args.out_dir / "summary.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
