"""BYO-Task External Harbor Stream, Code/Artifact Candidate Staging & Empirical Active Curriculum (`metron.core.external_tasks`).

Enables Metron to run multi-generation closed-loop evolution directly on ANY external
Harbor v1.0 benchmark directory — with ZERO `LawCourt`, ZERO built-in generator, and
native support for both JSON parameter candidates and code/file-patch artifacts.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from metron.core.harbor import HarborTaskSpec, load_harbor_task

_SAFE_CODE_KEYS = ("code", "source_code", "solution_code", "python_code")
_DEFAULT_CODE_FILENAME = "solution.py"


def _safe_relpath(rel: str) -> Path | None:
    raw = str(rel or "").strip().replace("\\", "/")
    if not raw or raw.startswith("/") or ".." in Path(raw).parts:
        return None
    p = Path(raw)
    if p.is_absolute() or any(part in ("", ".", "..") for part in p.parts):
        return None
    return p


def stage_candidate_artifacts(app_dir: Path, candidate: Mapping[str, Any]) -> list[str]:
    """Stage `candidate.json` plus any code/file artifacts (`code`, `source_code`, `files`) inside `app_dir`."""
    app_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    (app_dir / "candidate.json").write_text(json.dumps(dict(candidate), ensure_ascii=False), encoding="utf-8")
    written.append("candidate.json")

    code_text: str | None = None
    for k in _SAFE_CODE_KEYS:
        val = candidate.get(k)
        if isinstance(val, str) and val.strip():
            code_text = val
            break
    if code_text is not None:
        fname = _safe_relpath(str(candidate.get("filename") or _DEFAULT_CODE_FILENAME)) or Path(_DEFAULT_CODE_FILENAME)
        dst = app_dir / fname
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(code_text, encoding="utf-8")
        written.append(fname.as_posix())

    raw_files = candidate.get("files")
    if isinstance(raw_files, Mapping):
        for rel_k, content in raw_files.items():
            if not isinstance(content, str):
                continue
            rp = _safe_relpath(str(rel_k))
            if rp is None or rp.as_posix() == "candidate.json":
                continue
            dst = app_dir / rp
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(content, encoding="utf-8")
            written.append(rp.as_posix())

    return written


def load_external_harbor_stream(tasks_root: str | Path) -> list[HarborTaskSpec]:
    """Discover and load all valid Harbor v1.0 task directories under `tasks_root` (sorted deterministically)."""
    root = Path(tasks_root).resolve()
    if not root.exists():
        raise FileNotFoundError(f"External Harbor task stream path does not exist: {root}")
    candidates: list[Path] = []
    if (root / "task.toml").is_file():
        candidates.append(root)
    else:
        for toml_p in sorted(root.rglob("task.toml")):
            tdir = toml_p.parent
            if (
                (tdir / "instruction.md").is_file()
                and (tdir / "environment" / "candidate_schema.json").is_file()
                and (tdir / "tests" / "verify_candidate.py").is_file()
            ):
                candidates.append(tdir)
    specs = [load_harbor_task(d) for d in candidates]
    specs.sort(key=lambda t: (t.domain_id, t.task_id))
    return specs


def infer_stream_domain_id(tasks: Sequence[HarborTaskSpec], default: str = "external_stream") -> str:
    """Infer canonical domain identifier for an external Harbor stream."""
    doms = sorted({str(t.domain_id or "").strip() for t in tasks if str(t.domain_id or "").strip()})
    if len(doms) == 1:
        return doms[0]
    return default


class ActiveCurriculumSampler:
    """LawCourt-free empirical active curriculum sampler over any external Harbor task pool.

    Tracks empirical solve outcomes from `MetronArchive` traces (or explicit updates):
      - Unseen and near-boundary unsolved tasks (smallest `|min_margin|`) receive highest priority.
      - Solved tasks graduate out of the frontier queue into `solved_anchors()` for `FGT == 0` gating.
      - Zero dependence on analytical physical bounds (`LawCourt`) or domain-specific generators.
    """

    def __init__(self, tasks: Sequence[HarborTaskSpec], *, archive: Any | None = None) -> None:
        self.tasks: tuple[HarborTaskSpec, ...] = tuple(tasks)
        self.archive = archive
        self._attempts: dict[str, int] = {t.task_id: 0 for t in self.tasks}
        self._passed: dict[str, bool] = {t.task_id: False for t in self.tasks}
        self._best_margin: dict[str, float | None] = {t.task_id: None for t in self.tasks}
        self._by_id: dict[str, HarborTaskSpec] = {t.task_id: t for t in self.tasks}

    def sync_from_archive(self) -> None:
        """Refresh empirical pass/margin state from archived traces (read-only)."""
        if self.archive is None or not hasattr(self.archive, "list_traces"):
            return
        for tv in self.archive.list_traces():
            tid = str(getattr(tv, "task_id", "") or "")
            if tid not in self._by_id:
                continue
            cert = tv.read_certificate()
            self._attempts[tid] = self._attempts.get(tid, 0) + 1
            if bool(cert.get("passed")):
                self._passed[tid] = True
            mm = cert.get("min_margin")
            if mm is None and isinstance(cert.get("oracle_report"), Mapping):
                mm = cert["oracle_report"].get("min_margin")
            if isinstance(mm, (int, float)) and not isinstance(mm, bool) and math.isfinite(float(mm)):
                prev = self._best_margin.get(tid)
                self._best_margin[tid] = float(mm) if prev is None else max(prev, float(mm))

    def record_outcome(self, task_id: str, *, passed: bool, min_margin: float | None = None) -> None:
        if task_id not in self._by_id:
            return
        self._attempts[task_id] = self._attempts.get(task_id, 0) + 1
        if passed:
            self._passed[task_id] = True
        if isinstance(min_margin, (int, float)) and not isinstance(min_margin, bool) and math.isfinite(float(min_margin)):
            prev = self._best_margin.get(task_id)
            self._best_margin[task_id] = float(min_margin) if prev is None else max(prev, float(min_margin))

    def solved_anchors(self, *, max_anchors: int = 4) -> list[HarborTaskSpec]:
        """Return tightest solved tasks (smallest positive margin) as `FGT == 0` regression anchors."""
        solved = [t for t in self.tasks if self._passed.get(t.task_id, False)]
        solved.sort(
            key=lambda t: (
                abs(self._best_margin[t.task_id]) if self._best_margin.get(t.task_id) is not None else 1e6,
                t.task_id,
            )
        )
        return solved[: max(1, int(max_anchors))]

    def select_batch(self, generation_index: int, *, n_tasks: int = 2) -> list[HarborTaskSpec]:
        """Select an empirical curriculum batch prioritizing boundary unsolved + unseen tasks."""
        self.sync_from_archive()
        if not self.tasks:
            return []
        k = max(1, min(int(n_tasks), len(self.tasks)))
        unsolved = [t for t in self.tasks if not self._passed.get(t.task_id, False)]

        def _unsolved_rank(t: HarborTaskSpec) -> tuple[int, float, int, str]:
            att = self._attempts.get(t.task_id, 0)
            mm = self._best_margin.get(t.task_id)
            # Priority 0: never seen; Priority 1: attempted & closest to feasibility boundary (|margin| small)
            if att == 0:
                return (0, 0.0, 0, t.task_id)
            dist = abs(float(mm)) if mm is not None else 1e6
            return (1, dist, att, t.task_id)

        unsolved.sort(key=_unsolved_rank)
        chosen: list[HarborTaskSpec] = []
        if unsolved:
            # Rotate deterministically across generations when all unsolved tasks are still unseen
            unseen = [t for t in unsolved if self._attempts.get(t.task_id, 0) == 0]
            seen_unsolved = [t for t in unsolved if self._attempts.get(t.task_id, 0) > 0]
            # Reserve up to 1/3 slots for boundary-hard unsolved consolidation tasks when available
            n_boundary = min(len(seen_unsolved), max(1, k // 3)) if seen_unsolved else 0
            chosen.extend(seen_unsolved[:n_boundary])
            for t in unseen:
                if len(chosen) >= k:
                    break
                chosen.append(t)
            for t in seen_unsolved[n_boundary:]:
                if len(chosen) >= k:
                    break
                chosen.append(t)

        if len(chosen) < k:
            # Backfill with hardest solved tasks (smallest margin) so batch size stays steady
            rot = abs(int(generation_index)) % max(1, len(self.tasks))
            solved = self.solved_anchors(max_anchors=len(self.tasks))
            ordered = solved[rot % len(solved) :] + solved[: rot % len(solved)] if solved else []
            for t in ordered:
                if len(chosen) >= k:
                    break
                if t.task_id not in {c.task_id for c in chosen}:
                    chosen.append(t)
        return chosen[:k]

    def as_task_generator_fn(self, *, n_tasks: int = 2) -> Callable[[int], list[HarborTaskSpec]]:
        return lambda gen_idx: self.select_batch(gen_idx, n_tasks=n_tasks)

    def empirical_summary(self) -> dict[str, Any]:
        self.sync_from_archive()
        n = len(self.tasks)
        n_pass = sum(1 for v in self._passed.values() if v)
        return {
            "pool_size": n,
            "solved_count": n_pass,
            "empirical_solve_rate": round(n_pass / max(1, n), 4),
            "attempted_count": sum(1 for v in self._attempts.values() if v > 0),
        }


__all__ = [
    "ActiveCurriculumSampler",
    "infer_stream_domain_id",
    "load_external_harbor_stream",
    "stage_candidate_artifacts",
]
