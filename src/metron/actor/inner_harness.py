"""Layer 2: Unified OO-Harness Inheritance, White-Box Diffing, MetaDecomp Router & OS-Isolated Self-Test."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import difflib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
from types import ModuleType
from typing import Any, Mapping, Sequence

from metron.actor.inner_templates import (
    BASE_HARNESS_PY,
    BASE_PROMPT_MD,
    MAX_THIN_MEM_CHARS,
    run_codex_inner_solve,
)
from metron.core.digest import sha256_bytes
from metron.core.harbor import (
    HarborTaskSpec,
    extract_harbor_oracle_source,
    extract_harbor_verifier_source,
)
from metron.kernel.archive import LineageRecord, MetronArchive

_SAFE_BRANCH_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")
_LOADED_BRANCH_CACHE: dict[tuple[str, str], ModuleType] = {}
_LOADED_BRANCH_LOCK = threading.RLock()

_ASSET_ISO_DRIVER = r"""
import importlib.util, inspect, json, math, sys
from pathlib import Path
try:
    import resource
except ImportError:
    resource = None

req = json.loads(sys.stdin.read())
cpu_s = max(2, int(math.ceil(float(req.get("timeout_sec", 8.0)))))
if resource is not None:
    for name, val in (("RLIMIT_CPU", cpu_s), ("RLIMIT_FSIZE", 8 * 1024 * 1024)):
        c = getattr(resource, name, None)
        if c is not None:
            try:
                _, hard = resource.getrlimit(c)
                th = val if hard == resource.RLIM_INFINITY else min(val, hard)
                resource.setrlimit(c, (min(val, th), th))
            except (ValueError, OSError):
                pass

mp = Path(req["module_path"])
for sp in req.get("extra_paths") or []:
    if sp and sp not in sys.path:
        sys.path.insert(0, sp)
spec = importlib.util.spec_from_file_location("_asset_iso_" + mp.stem, str(mp))
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)
fn = getattr(mod, "self_test", None)
if not callable(fn):
    print("__ASSET_SELFTEST_JSON__:" + json.dumps({"passed": False, "error": "missing callable self_test()"}))
else:
    res = fn() if len(inspect.signature(fn).parameters) == 0 else fn({})
    ok = (res is not False) and (not isinstance(res, dict) or res.get("passed") is not False)
    print("__ASSET_SELFTEST_JSON__:" + json.dumps({"passed": bool(ok), "detail": str(res)[:240]}))
"""


def _validate_branch_id(branch_id: str) -> str:
    s = str(branch_id).strip()
    if not _SAFE_BRANCH_RE.match(s) or ".." in s:
        raise ValueError(f"Invalid branch_id {branch_id!r}; expected [A-Za-z0-9_.-] without '..'.")
    return s


def _camel_class_name(branch_id: str) -> str:
    parts = [p for p in re.split(r"[^A-Za-z0-9]+", branch_id) if p]
    stem = "".join(p[:1].upper() + p[1:] for p in parts) or "Custom"
    if stem[0].isdigit():
        stem = "Branch" + stem
    return stem if stem.endswith("Harness") else f"{stem}Harness"


@dataclass(frozen=True)
class AssetSelfTestResult:
    """Result of OS-isolated `python -I` execution of a harness asset's `self_test()`."""

    module_path: str
    passed: bool
    detail: str = ""
    error: str | None = None
    wall_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_asset_self_test(
    module_path: str | Path,
    *,
    extra_paths: Sequence[str | Path] = (),
    timeout_sec: float = 10.0,
) -> AssetSelfTestResult:
    """Execute `self_test()` of a tool/policy `.py` file inside an OS-isolated `python -I` subprocess."""
    mp = Path(module_path).resolve()
    t0 = time.perf_counter()
    if not mp.is_file():
        return AssetSelfTestResult(str(mp), False, error=f"missing asset file: {mp}")
    env = {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    if "PATH" in os.environ:
        env["PATH"] = os.environ["PATH"]
    req = {"module_path": str(mp), "extra_paths": [str(Path(p).resolve()) for p in extra_paths], "timeout_sec": float(timeout_sec)}
    with tempfile.TemporaryDirectory(prefix="metron_asset_iso_") as tmp_s:
        proc = subprocess.Popen(
            [sys.executable, "-I", "-c", _ASSET_ISO_DRIVER],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=tmp_s, env=env,
        )
        try:
            out, err = proc.communicate(input=json.dumps(req), timeout=max(2.0, float(timeout_sec)))
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            return AssetSelfTestResult(str(mp), False, error=f"self_test timeout ({timeout_sec:.1f}s)", wall_sec=round(time.perf_counter() - t0, 3))
        dt = round(time.perf_counter() - t0, 3)
        if proc.returncode != 0:
            return AssetSelfTestResult(str(mp), False, error=f"rc={proc.returncode}: {(err or out or '').strip()[-200:]}", wall_sec=dt)
        for line in reversed((out or "").splitlines()):
            if line.startswith("__ASSET_SELFTEST_JSON__:"):
                parsed = json.loads(line[len("__ASSET_SELFTEST_JSON__:"):])
                return AssetSelfTestResult(str(mp), bool(parsed.get("passed")), str(parsed.get("detail") or ""), parsed.get("error"), dt)
        return AssetSelfTestResult(str(mp), False, error="missing __ASSET_SELFTEST_JSON__ output", wall_sec=dt)


@dataclass(frozen=True)
class InnerSolveResult:
    """Normalized execution output returned by `BaseInnerHarness.solve(...)`."""

    task_id: str
    branch_id: str
    passed: bool
    calls_used: int
    first_pass_call: int | None
    best_min_margin: float | None
    best_primary_score: float | None
    best_candidate: dict[str, Any] | None
    best_report: dict[str, Any] = field(default_factory=dict)
    oob_count: int = 0
    shell_command_count: int = 0
    wall_sec: float = 0.0
    timed_out: bool = False
    trajectory_jsonl: str = ""
    mcp_ledger_jsonl: str = ""
    workspace_files: tuple[str, ...] = ()
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, *, include_raw_logs: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "task_id": self.task_id, "branch_id": self.branch_id, "passed": self.passed,
            "calls_used": self.calls_used, "first_pass_call": self.first_pass_call,
            "best_min_margin": self.best_min_margin, "best_primary_score": self.best_primary_score,
            "best_candidate": self.best_candidate, "best_report": self.best_report,
            "oob_count": self.oob_count, "shell_command_count": self.shell_command_count,
            "wall_sec": round(self.wall_sec, 2), "timed_out": self.timed_out,
            "workspace_files": list(self.workspace_files), "error": self.error, "metadata": self.metadata,
        }
        if include_raw_logs:
            out["trajectory_jsonl"] = self.trajectory_jsonl
            out["mcp_ledger_jsonl"] = self.mcp_ledger_jsonl
        return out


def init_base_inner_harness(
    archive: MetronArchive, *, aligned_verifier_digest: str = "V0", overwrite: bool = False
) -> Path:
    """Write the general, domain-agnostic `inner_harnesses/base_v0/` package in `archive`."""
    base_dir = archive.inner_harnesses_dir / "base_v0"
    if (base_dir / "harness.py").is_file() and not overwrite:
        (base_dir / "skills").mkdir(parents=True, exist_ok=True)
        return base_dir
    (base_dir / "tools").mkdir(parents=True, exist_ok=True)
    (base_dir / "policies").mkdir(parents=True, exist_ok=True)
    (base_dir / "skills").mkdir(parents=True, exist_ok=True)
    meta = {
        "branch_id": "base_v0", "parent_id": None, "class_name": "BaseInnerHarness",
        "domain_cluster": "*", "aligned_verifier_digest": str(aligned_verifier_digest),
        "status": "ACTIVE", "design_lessons": [], "coverage_tags": ["*"],
        "schema_keys": [], "track": "*",
    }
    (base_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (base_dir / "harness.py").write_text(BASE_HARNESS_PY, encoding="utf-8")
    (base_dir / "prompt.md").write_text(BASE_PROMPT_MD, encoding="utf-8")
    (base_dir / "thin_mem.md").write_text("", encoding="utf-8")
    if "base_v0" not in archive.latest_node_states(kind="inner_harness"):
        archive.record_lineage(
            LineageRecord(
                node_id="base_v0", parent_id=None, kind="inner_harness", domain_cluster="*",
                aligned_verifier_digest=str(aligned_verifier_digest), score=None, cost=0.0,
                status="ACTIVE", summary="Initial general domain-agnostic BaseInnerHarness (A0).",
                path=archive.rel_path(base_dir),
            )
        )
    return base_dir


def _load_branch_module(harness_py: Path) -> ModuleType:
    rp = harness_py.resolve()
    digest = sha256_bytes(rp.read_bytes())
    meta_p = rp.parent / "meta.json"
    bid = rp.parent.name
    if meta_p.is_file():
        try:
            bid = str(json.loads(meta_p.read_text(encoding="utf-8")).get("branch_id") or bid)
        except Exception:
            pass
    cache_key = (bid, digest)
    with _LOADED_BRANCH_LOCK:
        if cache_key in _LOADED_BRANCH_CACHE:
            return _LOADED_BRANCH_CACHE[cache_key]
        mod_name = f"_metron_inner_{bid}_{digest[:10]}"
        spec = importlib.util.spec_from_file_location(mod_name, str(rp))
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load Inner-Harness module: {rp}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        _LOADED_BRANCH_CACHE[cache_key] = mod
        return mod


def _find_harness_class(mod: ModuleType, preferred_name: str | None = None) -> type:
    if preferred_name and isinstance(getattr(mod, preferred_name, None), type):
        return getattr(mod, preferred_name)
    cands = [
        obj for _, obj in vars(mod).items()
        if isinstance(obj, type) and getattr(obj, "__module__", "") == mod.__name__
        and callable(getattr(obj, "solve", None))
    ]
    if not cands:
        raise ValueError(f"No Inner-Harness class with `solve(...)` found in {mod.__file__}")
    return cands[-1]


def _resolve_parent_dir(branch_dir: Path, parent_id: str, extra_roots: Sequence[Path] = ()) -> Path:
    env_root = os.environ.get("METRON_INNER_HARNESSES_DIR", "").strip()
    candidates: list[Path] = [
        branch_dir.parent / parent_id,
        *([Path(env_root) / parent_id] if env_root else []),
        *[Path(r) / parent_id for r in extra_roots],
        branch_dir.parent / "parent_branch",
    ]
    for c in candidates:
        if (c / "harness.py").is_file():
            return c.resolve()
    raise FileNotFoundError(f"Parent Inner-Harness {parent_id!r} not found for {branch_dir}")


def load_parent_harness_class(child_file: str | Path) -> type:
    """Resolve and load the parent Inner-Harness Python class for OO-Harness subclassing."""
    branch_dir = Path(child_file).resolve().parent
    meta = json.loads((branch_dir / "meta.json").read_text(encoding="utf-8"))
    parent_id = meta.get("parent_id")
    if not parent_id:
        raise ValueError(f"Branch {branch_dir.name!r} has no parent_id in meta.json.")
    parent_dir = _resolve_parent_dir(branch_dir, str(parent_id))
    parent_meta = json.loads((parent_dir / "meta.json").read_text(encoding="utf-8"))
    return _find_harness_class(_load_branch_module(parent_dir / "harness.py"), parent_meta.get("class_name"))


def derive_subclass_branch(
    archive: MetronArchive, parent_id: str, sub_id: str, *,
    domain_cluster: str = "*", aligned_verifier_digest: str | None = None,
    target_dir: str | Path | None = None, class_name: str | None = None,
    coverage_tags: Sequence[str] = (), schema_keys: Sequence[str] = (),
    track: str = "*", record_in_lineage: bool = False,
) -> Path:
    """Derive an OO-Harness child branch inheriting from `parent_id` via real Python subclassing."""
    pid, sid = _validate_branch_id(parent_id), _validate_branch_id(sub_id)
    parent_dir = archive.inner_harnesses_dir / pid
    if not (parent_dir / "harness.py").is_file():
        raise FileNotFoundError(f"Parent branch missing: {parent_dir}")
    parent_meta = json.loads((parent_dir / "meta.json").read_text(encoding="utf-8"))

    sub_dir = Path(target_dir).resolve() if target_dir is not None else (archive.inner_harnesses_dir / sid)
    (sub_dir / "tools").mkdir(parents=True, exist_ok=True)
    (sub_dir / "policies").mkdir(parents=True, exist_ok=True)
    (sub_dir / "skills").mkdir(parents=True, exist_ok=True)
    cls_name = class_name or _camel_class_name(sid)
    eff_digest = str(aligned_verifier_digest or parent_meta.get("aligned_verifier_digest") or "V0")
    eff_tags = coverage_tags if coverage_tags else [t for t in (parent_meta.get("coverage_tags") or ()) if str(t).strip() != "*"]
    eff_keys = schema_keys if schema_keys else (parent_meta.get("schema_keys") or ())
    eff_track = track if track != "*" else str(parent_meta.get("track") or "*")
    meta = {
        "branch_id": sid, "parent_id": pid, "class_name": cls_name,
        "domain_cluster": str(domain_cluster), "aligned_verifier_digest": eff_digest,
        "status": "CANDIDATE", "design_lessons": list(parent_meta.get("design_lessons") or []),
        "coverage_tags": list(dict.fromkeys(str(t) for t in eff_tags if str(t).strip())),
        "schema_keys": sorted({str(k) for k in eff_keys if str(k).strip()}),
        "track": str(eff_track),
    }
    (sub_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (sub_dir / "harness.py").write_text(
        f'"""OO-Harness subclass `{sid}` inheriting from `{pid}`."""\n'
        "from __future__ import annotations\n\n"
        "from pathlib import Path\n\n"
        "from metron.actor.inner_harness import load_parent_harness_class\n"
        "from metron.core.harbor import HarborTaskSpec\n\n"
        "BaseParentHarness = load_parent_harness_class(__file__)\n\n\n"
        f"class {cls_name}(BaseParentHarness):\n"
        f'    """Specialized Inner-Harness for `{domain_cluster}` inheriting from `{pid}`."""\n\n'
        "    def extra_prompt_guidance(self, task_spec: HarborTaskSpec, work_dir: Path, max_calls: int) -> str:\n"
        "        return super().extra_prompt_guidance(task_spec, work_dir, max_calls)\n",
        encoding="utf-8",
    )
    parent_thin = (parent_dir / "thin_mem.md").read_text(encoding="utf-8") if (parent_dir / "thin_mem.md").is_file() else ""
    (sub_dir / "thin_mem.md").write_text(parent_thin[:MAX_THIN_MEM_CHARS], encoding="utf-8")
    if record_in_lineage:
        archive.record_lineage(
            LineageRecord(
                node_id=sid, parent_id=pid, kind="inner_harness", domain_cluster=str(domain_cluster),
                aligned_verifier_digest=eff_digest, score=None, cost=0.0, status="CANDIDATE",
                summary=f"Derived OO subclass `{sid}` from `{pid}`.", path=archive.rel_path(sub_dir),
            )
        )
    return sub_dir


def load_inner_harness_instance(
    archive_or_branch_dir: MetronArchive | str | Path,
    branch_id: str | None = None,
    *,
    extra_roots: Sequence[str | Path] = (),
) -> Any:
    """Load and instantiate a branch's OO-Harness class with its full ancestor chain."""
    if isinstance(archive_or_branch_dir, MetronArchive):
        bdir = (archive_or_branch_dir.inner_harnesses_dir / (branch_id or "base_v0")).resolve()
        roots = [archive_or_branch_dir.inner_harnesses_dir, *[Path(r) for r in extra_roots]]
    else:
        bdir = Path(archive_or_branch_dir).resolve()
        roots = [bdir.parent, *[Path(r) for r in extra_roots]]
    if not (bdir / "harness.py").is_file():
        raise FileNotFoundError(f"Inner-Harness module missing: {bdir / 'harness.py'}")

    ancestors: list[Path] = []
    seen: set[Path] = set()
    cur = bdir
    while True:
        pid = json.loads((cur / "meta.json").read_text(encoding="utf-8")).get("parent_id")
        if not pid:
            break
        pdir = _resolve_parent_dir(cur, str(pid), extra_roots=roots)
        if pdir in seen:
            raise ValueError(f"Inheritance cycle detected at {pdir}")
        seen.add(pdir)
        ancestors.append(pdir)
        cur = pdir
    ancestors.reverse()
    meta = json.loads((bdir / "meta.json").read_text(encoding="utf-8"))
    cls = _find_harness_class(_load_branch_module(bdir / "harness.py"), meta.get("class_name"))
    return cls(bdir, parent_dirs=ancestors, meta=meta)


@dataclass(frozen=True)
class InnerBranchDiffReport:
    """White-box file & line diff between two OO-Harness branch directories."""

    before_branch_id: str
    after_branch_id: str
    harness_py_changed: bool
    harness_py_diff: tuple[str, ...]
    prompt_md_changed: bool
    prompt_md_diff: tuple[str, ...]
    added_tools: tuple[str, ...]
    modified_tools: tuple[str, ...]
    removed_tools: tuple[str, ...]
    added_policies: tuple[str, ...]
    modified_policies: tuple[str, ...]
    removed_policies: tuple[str, ...]
    file_diffs: dict[str, tuple[str, ...]]
    thin_mem_before_chars: int
    thin_mem_after_chars: int
    thin_mem_diff: tuple[str, ...]
    added_design_lessons: tuple[str, ...]
    added_skills: tuple[str, ...] = ()
    modified_skills: tuple[str, ...] = ()
    removed_skills: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["file_diffs"] = {k: list(v) for k, v in self.file_diffs.items()}
        return d

    def render_markdown(self) -> str:
        return "\n".join([
            f"### White-Box OO-Harness Diff (`{self.before_branch_id}` -> `{self.after_branch_id}`)",
            f"- `harness.py` modified: **{self.harness_py_changed}**",
            f"- `prompt.md` modified: **{self.prompt_md_changed}**",
            f"- `tools/` added / modified / removed: `{list(self.added_tools)}` / `{list(self.modified_tools)}` / `{list(self.removed_tools)}`",
            f"- `policies/` added / modified / removed: `{list(self.added_policies)}` / `{list(self.modified_policies)}` / `{list(self.removed_policies)}`",
            f"- `skills/` added / modified / removed: `{list(self.added_skills)}` / `{list(self.modified_skills)}` / `{list(self.removed_skills)}`",
            f"- `thin_mem.md` chars: {self.thin_mem_before_chars} -> {self.thin_mem_after_chars} ({self.thin_mem_after_chars - self.thin_mem_before_chars:+d})",
            f"- Added `design_lessons`: {list(self.added_design_lessons)}",
        ]) + "\n"


def _unified(before_text: str, after_text: str, label: str, max_lines: int = 120) -> tuple[str, ...]:
    if before_text == after_text:
        return ()
    return tuple(list(difflib.unified_diff(
        before_text.splitlines(), after_text.splitlines(),
        fromfile=f"before/{label}", tofile=f"after/{label}", lineterm="",
    ))[:max_lines])


def _scan_skill_files(branch_dir: Path) -> dict[str, str]:
    sdir = branch_dir / "skills"
    if not sdir.is_dir():
        return {}
    out: dict[str, str] = {}
    for p in sorted(sdir.glob("*.md")):
        if not p.name.startswith("_"):
            out[p.name] = p.read_text(encoding="utf-8")
    for p in sorted(sdir.glob("*/SKILL.md")):
        if not p.parent.name.startswith("_"):
            out[f"{p.parent.name}/SKILL.md"] = p.read_text(encoding="utf-8")
    return out


def diff_inner_branches(before_dir: str | Path, after_dir: str | Path) -> InnerBranchDiffReport:
    """Compute exact white-box diffs across `harness.py`, `prompt.md`, `tools/`, `policies/`, `skills/`, and `thin_mem.md`."""
    bdir, adir = Path(before_dir).resolve(), Path(after_dir).resolve()
    _r = lambda p: p.read_text(encoding="utf-8") if p.is_file() else ""
    b_meta = json.loads(_r(bdir / "meta.json")) if (bdir / "meta.json").is_file() else {}
    a_meta = json.loads(_r(adir / "meta.json")) if (adir / "meta.json").is_file() else {}
    h_diff = _unified(_r(bdir / "harness.py"), _r(adir / "harness.py"), "harness.py")
    p_diff = _unified(_r(bdir / "prompt.md"), _r(adir / "prompt.md"), "prompt.md")
    b_thin, a_thin = _r(bdir / "thin_mem.md"), _r(adir / "thin_mem.md")
    t_diff = _unified(b_thin, a_thin, "thin_mem.md")

    file_diffs: dict[str, tuple[str, ...]] = {}
    sub_changes: dict[str, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = {}
    for sub in ("tools", "policies"):
        bf = {p.name: _r(p) for p in sorted((bdir / sub).glob("*.py"))} if (bdir / sub).is_dir() else {}
        af = {p.name: _r(p) for p in sorted((adir / sub).glob("*.py"))} if (adir / sub).is_dir() else {}
        sub_changes[sub] = (
            tuple(sorted(k for k in af if k not in bf)),
            tuple(sorted(k for k in af if k in bf and af[k] != bf[k])),
            tuple(sorted(k for k in bf if k not in af)),
        )
        for fname in sorted(set(bf) | set(af)):
            d = _unified(bf.get(fname, ""), af.get(fname, ""), f"{sub}/{fname}")
            if d:
                file_diffs[f"{sub}/{fname}"] = d

    bsk, ask = _scan_skill_files(bdir), _scan_skill_files(adir)
    skill_changes = (
        tuple(sorted(k for k in ask if k not in bsk)),
        tuple(sorted(k for k in ask if k in bsk and ask[k] != bsk[k])),
        tuple(sorted(k for k in bsk if k not in ask)),
    )
    for sname in sorted(set(bsk) | set(ask)):
        d = _unified(bsk.get(sname, ""), ask.get(sname, ""), f"skills/{sname}")
        if d:
            file_diffs[f"skills/{sname}"] = d

    b_dis = {str(x).strip().lstrip("./") for x in (b_meta.get("disabled_assets") or ()) if str(x).strip()}
    a_dis = {str(x).strip().lstrip("./") for x in (a_meta.get("disabled_assets") or ()) if str(x).strip()}
    new_dis = a_dis - b_dis
    dis_tools = {
        (Path(d).name if Path(d).name.endswith(".py") else f"{Path(d).name}.py")
        for d in new_dis if d.startswith("tools/") or ("/" not in d and d.endswith(".py"))
    }
    dis_pols = {
        (Path(d).name if Path(d).name.endswith(".py") else f"{Path(d).name}.py")
        for d in new_dis if d.startswith("policies/")
    }
    dis_skills = {
        (d[len("skills/"):] if d.startswith("skills/") else d)
        for d in new_dis if not d.startswith(("tools/", "policies/")) and not d.endswith(".py")
    }
    if b_dis != a_dis:
        file_diffs["meta.json:disabled_assets"] = _unified(
            "\n".join(sorted(b_dis)), "\n".join(sorted(a_dis)), "meta.json:disabled_assets"
        )

    b_less = {str(x) for x in (b_meta.get("design_lessons") or ())}
    a_less = tuple(str(x) for x in (a_meta.get("design_lessons") or ()) if str(x) not in b_less)
    return InnerBranchDiffReport(
        before_branch_id=str(b_meta.get("branch_id") or bdir.name),
        after_branch_id=str(a_meta.get("branch_id") or adir.name),
        harness_py_changed=bool(h_diff), harness_py_diff=h_diff,
        prompt_md_changed=bool(p_diff), prompt_md_diff=p_diff,
        added_tools=sub_changes["tools"][0], modified_tools=sub_changes["tools"][1],
        removed_tools=tuple(sorted(set(sub_changes["tools"][2]) | dis_tools)),
        added_policies=sub_changes["policies"][0], modified_policies=sub_changes["policies"][1],
        removed_policies=tuple(sorted(set(sub_changes["policies"][2]) | dis_pols)),
        file_diffs=file_diffs, thin_mem_before_chars=len(b_thin), thin_mem_after_chars=len(a_thin),
        thin_mem_diff=t_diff, added_design_lessons=a_less,
        added_skills=skill_changes[0], modified_skills=skill_changes[1],
        removed_skills=tuple(sorted(set(skill_changes[2]) | dis_skills)),
    )


@dataclass(frozen=True)
class RouteBranchDecision:
    """Result of test-time branch selection under the MetaDecomp coverage gate."""

    selected_branch_id: str
    selected_branch_dir: str
    coverage_score: float
    fell_back_to_base: bool
    reason: str
    evaluated_branches: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_branch_id": self.selected_branch_id, "selected_branch_dir": self.selected_branch_dir,
            "coverage_score": round(self.coverage_score, 4), "fell_back_to_base": self.fell_back_to_base,
            "reason": self.reason, "evaluated_branches": list(self.evaluated_branches),
        }


def _default_coverage_score(branch_meta: Mapping[str, Any], task_spec: HarborTaskSpec) -> float:
    b_dom, t_dom = str(branch_meta.get("domain_cluster") or "*"), str(task_spec.domain_id or "")
    dom_s = 1.0 if (b_dom == t_dom and t_dom) else (0.5 if (b_dom != "*" and t_dom and (b_dom in t_dom or t_dom in b_dom)) else 0.0)
    b_keys = {str(k) for k in (branch_meta.get("schema_keys") or ())}
    t_props = task_spec.candidate_schema.get("properties") if isinstance(task_spec.candidate_schema, Mapping) else {}
    t_keys = {str(k) for k in (t_props.keys() if isinstance(t_props, Mapping) else ())}
    sch_s = (len(b_keys & t_keys) / float(len(b_keys | t_keys))) if (b_keys and t_keys) else (0.5 if dom_s >= 1.0 else 0.0)
    b_tags = {str(t).lower() for t in (branch_meta.get("coverage_tags") or ()) if str(t) != "*"}
    t_tags = {str(t).lower() for t in (task_spec.metadata.get("tags") or ())} | {t_dom.lower(), task_spec.track.lower()}
    tag_s = (len(b_tags & t_tags) / float(len(b_tags))) if b_tags else dom_s
    trk_m = 1.0 if str(branch_meta.get("track") or "*") in ("*", task_spec.track) else 0.25
    return round(min(1.0, (0.50 * dom_s + 0.30 * sch_s + 0.20 * tag_s) * trk_m), 4)


def route_inner_harness(
    archive: MetronArchive, task_spec: HarborTaskSpec, *,
    active_verifier_digest: str, min_coverage: float = 0.60, router_policy_module: Any | None = None,
) -> RouteBranchDecision:
    """Select best matching ACTIVE, verifier-aligned branch; fall back to `base_v0` below `min_coverage`."""
    base_dir = init_base_inner_harness(archive, aligned_verifier_digest=active_verifier_digest)
    eff_min = float(getattr(router_policy_module, "MIN_COVERAGE", min_coverage) if router_policy_module else min_coverage)
    latest_lin = archive.latest_node_states(kind="inner_harness")
    score_fn = getattr(router_policy_module, "score_branch_coverage", None)
    task_info = {
        "task_id": task_spec.task_id, "domain_id": task_spec.domain_id, "track": task_spec.track,
        "tags": list(task_spec.metadata.get("tags") or ()),
        "schema_keys": sorted((task_spec.candidate_schema.get("properties") or {}).keys())
        if isinstance(task_spec.candidate_schema, Mapping) else [],
    }
    evaluated: list[dict[str, Any]] = []
    best: tuple[float, float, str, Path] | None = None

    for bdir in sorted(p for p in archive.inner_harnesses_dir.iterdir() if p.is_dir()):
        bid = bdir.name
        if bid == "base_v0" or not (bdir / "meta.json").is_file():
            continue
        meta = json.loads((bdir / "meta.json").read_text(encoding="utf-8"))
        lin_rec = latest_lin.get(bid)
        status = str(lin_rec.status if lin_rec is not None else meta.get("status", "ACTIVE")).upper()
        b_vdig = str(meta.get("aligned_verifier_digest") or "")
        if status != "ACTIVE":
            evaluated.append({"branch_id": bid, "eligible": False, "reason": f"status={status}", "coverage": 0.0})
            continue
        if active_verifier_digest and b_vdig != active_verifier_digest:
            evaluated.append({"branch_id": bid, "eligible": False, "reason": f"stale_verifier({b_vdig}!={active_verifier_digest})", "coverage": 0.0})
            continue
        cov = float(score_fn(meta, task_info)) if callable(score_fn) else _default_coverage_score(meta, task_spec)
        l_sc = float(lin_rec.score) if (lin_rec and lin_rec.score is not None) else 0.0
        elig = cov >= eff_min
        evaluated.append({"branch_id": bid, "eligible": elig, "coverage": round(cov, 4), "lineage_score": l_sc,
                          "reason": "matched" if elig else f"below_min_coverage({cov:.3f}<{eff_min:.2f})"})
        if elig and (best is None or (cov, l_sc) > best[:2]):
            best = (cov, l_sc, bid, bdir)

    if best is None:
        return RouteBranchDecision(
            "base_v0", str(base_dir), 0.0, True,
            f"metadecomp_fallback_to_base_v0 (no ACTIVE aligned branch >= {eff_min:.2f})", tuple(evaluated),
        )
    cov, _, bid, bdir = best
    return RouteBranchDecision(bid, str(bdir), cov, False, f"routed_to_specialized_subclass:{bid}(coverage={cov:.3f})", tuple(evaluated))


__all__ = [
    "AssetSelfTestResult",
    "InnerBranchDiffReport",
    "InnerSolveResult",
    "MAX_THIN_MEM_CHARS",
    "RouteBranchDecision",
    "derive_subclass_branch",
    "diff_inner_branches",
    "extract_harbor_oracle_source",
    "extract_harbor_verifier_source",
    "init_base_inner_harness",
    "load_inner_harness_instance",
    "load_parent_harness_class",
    "route_inner_harness",
    "run_asset_self_test",
    "run_codex_inner_solve",
]
