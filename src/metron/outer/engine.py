"""Metron Outer-Harness Engine: Bottleneck-Routed Single-Factor Ratchet & Continual Curriculum.

Coordinates:
  1. Episode execution through any domain-agnostic TaskEnvironment
  2. Deterministic bottleneck diagnosis & SDPO/OPSD privileged feedback export
  3. Single-factor mutation proposal (via pluggable MetaProposer) & strict invariant validation
  4. Metrological Selection Gate with RegressionBudget (FGT) enforcement & automatic rollback
  5. Long-horizon continual curriculum execution with FGT / BWT / FWT / Cumulative CPG accounting
"""

from __future__ import annotations

import ast
import json
import math
import os
import py_compile
import statistics
import subprocess
import sys
import tempfile
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

from metron.core.journal import JournalStore
from metron.core.types import utc_now_iso
from metron.outer.archive import ArchiveEntry, ParentSelectStrategy, ParetoArchive
from metron.outer.bundle import (
    ALL_MUTATION_AXES,
    DEFAULT_MAX_ALWAYS_CHARS,
    DEFAULT_MAX_EPISODIC_ENTRIES,
    METABOLISM_AXES,
    HarnessBundle,
    HarnessMutation,
    _normalize_lib_module_name,
    apply_mutation,
    create_empty_bundle,
    validate_lightweight_episodic,
)
from metron.outer.diagnose import BottleneckDiagnosis, diagnose, export_sdpo_record
from metron.outer.metabolism import (
    build_sink_mutation,
    find_promotion_or_sink_candidates,
    propose_prune_mutation,
)
from metron.outer.metrics import (
    LongHorizonMetrics,
    RegressionBudget,
    check_regression_gate,
    compute_long_horizon_metrics,
    cost_units,
    oriented_score,
)
from metron.outer.multifidelity import MultiFidelityResidualDataset
from metron.outer.protocol import EpisodeCost, EpisodeOutcome, OuterTask, TaskEnvironment


@runtime_checkable
class MetaProposer(Protocol):
    """Pluggable single-factor mutation proposer (LLM-backed or deterministic)."""

    def propose(
        self,
        bundle: HarnessBundle,
        diagnosis: BottleneckDiagnosis,
        failed_mutations: Sequence[dict[str, Any]],
        allowed_axes: Sequence[str],
    ) -> HarnessMutation | None:
        ...


class CallableMetaProposer:
    """Wrap any external or LLM-backed proposer callable as a MetaProposer."""

    def __init__(
        self,
        fn: Callable[
            [HarnessBundle, BottleneckDiagnosis, Sequence[dict[str, Any]], Sequence[str]],
            HarnessMutation | None,
        ],
        *,
        tokens_per_call: int = 0,
        cost_fn: Callable[[HarnessBundle, BottleneckDiagnosis], EpisodeCost] | None = None,
    ) -> None:
        self._fn = fn
        self._tokens_per_call = int(tokens_per_call)
        self._cost_fn = cost_fn
        self.last_proposal_cost: EpisodeCost = EpisodeCost()

    def propose(
        self,
        bundle: HarnessBundle,
        diagnosis: BottleneckDiagnosis,
        failed_mutations: Sequence[dict[str, Any]],
        allowed_axes: Sequence[str],
    ) -> HarnessMutation | None:
        mut = self._fn(bundle, diagnosis, failed_mutations, allowed_axes)
        if self._cost_fn is not None:
            self.last_proposal_cost = self._cost_fn(bundle, diagnosis)
        elif self._tokens_per_call > 0:
            self.last_proposal_cost = EpisodeCost(meta_evolver_tokens=self._tokens_per_call)
        else:
            self.last_proposal_cost = EpisodeCost()
        return mut


class HeuristicMetabolismProposer:
    """Deterministic proposer for offline consolidation (pruning, trigger promotion, sinking)."""

    def __init__(
        self,
        *,
        sink_registry: Mapping[str, tuple[str, str]] | None = None,
        min_unused_episodes: int = 3,
        min_recurrence: int = 2,
        meta_tokens_per_proposal: int = 120,
    ) -> None:
        self.sink_registry = dict(sink_registry or {})
        self.min_unused_episodes = int(min_unused_episodes)
        self.min_recurrence = int(min_recurrence)
        self.meta_tokens_per_proposal = int(meta_tokens_per_proposal)
        self.last_proposal_cost: EpisodeCost = EpisodeCost()

    def propose(
        self,
        bundle: HarnessBundle,
        diagnosis: BottleneckDiagnosis,
        failed_mutations: Sequence[dict[str, Any]],
        allowed_axes: Sequence[str],
    ) -> HarnessMutation | None:
        self.last_proposal_cost = EpisodeCost(meta_evolver_tokens=self.meta_tokens_per_proposal)
        failed_keys = {
            (str(f.get("mutation_axis", "")), str(f.get("mutation_target", "")))
            for f in failed_mutations
            if f.get("base_bundle_digest") == bundle.bundle_digest
        }

        if "metabolism_prune" in allowed_axes:
            mut = propose_prune_mutation(
                bundle, diagnosis, min_unused_episodes=self.min_unused_episodes
            )
            if mut is not None and (mut.mutation_axis, mut.mutation_target) not in failed_keys:
                return mut

        if "metabolism_sink" in allowed_axes and self.sink_registry:
            candidates = find_promotion_or_sink_candidates(
                bundle, min_recurrence=self.min_recurrence
            )
            for cand in candidates:
                sig = cand["signature"]
                if not cand["code_sinkable"] or sig not in self.sink_registry:
                    continue
                lib_name, source = self.sink_registry[sig]
                if ("metabolism_sink", lib_name) in failed_keys:
                    continue
                return build_sink_mutation(
                    lib_name=lib_name,
                    source=source,
                    summary=f"Sink recurring signature '{sig}' into code/lib/{lib_name}.py",
                    remove_episodic_signatures=[sig],
                    evidence_refs=cand["distinct_task_ids"],
                )

        if "context_trigger" in allowed_axes:
            candidates = find_promotion_or_sink_candidates(
                bundle, min_recurrence=self.min_recurrence
            )
            for cand in candidates:
                sig = cand["signature"]
                tid = f"trig_{sig[:40].replace('+', '_').replace(' ', '_')}"
                if ("context_trigger", tid) in failed_keys:
                    continue
                body = " ".join(cand["lessons"][:2]).strip() or f"Avoid fault pattern: {sig}"
                return HarnessMutation(
                    mutation_axis="context_trigger",
                    mutation_target=tid,
                    summary=f"Promote recurring signature '{sig}' to selective trigger card",
                    payload={
                        "trigger_id": tid,
                        "match_domains": cand["domains"],
                        "match_faults": cand["fault_codes"],
                        "body": body,
                        "evidence_refs": cand["distinct_task_ids"],
                    },
                    evidence_refs=tuple(cand["distinct_task_ids"]),
                )

        if "context_episodic" in allowed_axes and diagnosis.evidence_task_ids:
            tid = diagnosis.evidence_task_ids[0]
            top_faults = sorted(diagnosis.fault_counts.keys())
            sig = "+".join(top_faults) if top_faults else f"failure_{tid}"
            entry_id = f"epi_{bundle.gen_id}_{tid}"
            if ("context_episodic", entry_id) not in failed_keys:
                return HarnessMutation(
                    mutation_axis="context_episodic",
                    mutation_target=entry_id,
                    summary=f"Record episodic failure lesson for task '{tid}'",
                    payload={
                        "entry_id": entry_id,
                        "task_id": tid,
                        "domain": "",
                        "fault_codes": top_faults,
                        "signature": sig,
                        "lesson": f"Observed failure on {tid} ({sig}): {diagnosis.reason}",
                        "evidence_ref": f"episode:{tid}:{bundle.gen_id}",
                    },
                    evidence_refs=(tid,),
                )

        self.last_proposal_cost = EpisodeCost()
        return None


@dataclass(frozen=True)
class EvolutionStepResult:
    step_index: int
    base_bundle: HarnessBundle
    candidate_bundle: HarnessBundle | None
    active_bundle: HarnessBundle
    diagnosis: BottleneckDiagnosis
    mutation: HarnessMutation | None
    adopted: bool
    reason: str
    train_outcomes: dict[str, EpisodeOutcome] = field(default_factory=dict)
    base_val_outcomes: dict[str, EpisodeOutcome] = field(default_factory=dict)
    cand_val_outcomes: dict[str, EpisodeOutcome] = field(default_factory=dict)
    base_anchor_outcomes: dict[str, EpisodeOutcome] = field(default_factory=dict)
    cand_anchor_outcomes: dict[str, EpisodeOutcome] = field(default_factory=dict)
    regression_violations: list[str] = field(default_factory=list)
    step_cost: EpisodeCost = field(default_factory=EpisodeCost)
    sdpo_records_written: int = 0
    pareto_inserted: bool = False
    pareto_evicted: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class CurriculumReport:
    initial_bundle: HarnessBundle
    final_bundle: HarnessBundle
    steps: list[EvolutionStepResult]
    eval_matrix: list[dict[str, EpisodeOutcome]]
    cold_start_outcomes: dict[str, EpisodeOutcome]
    metrics: LongHorizonMetrics
    adopted_steps: int
    rejected_steps: int
    sdpo_export_path: Path | None


def _toposort_tasks(tasks: Sequence[OuterTask]) -> list[OuterTask]:
    """Deterministically topologically sort tasks by `dependencies`, preserving input order on ties."""
    by_id: dict[str, OuterTask] = {}
    order_index: dict[str, int] = {}
    for idx, t in enumerate(tasks):
        if t.task_id in by_id:
            raise ValueError(f"Duplicate task_id in curriculum: {t.task_id!r}")
        by_id[t.task_id] = t
        order_index[t.task_id] = idx

    in_deg: dict[str, int] = {t.task_id: 0 for t in tasks}
    dependents: dict[str, list[str]] = {t.task_id: [] for t in tasks}
    for t in tasks:
        for dep in t.dependencies:
            if dep in by_id:
                in_deg[t.task_id] += 1
                dependents[dep].append(t.task_id)

    ready = sorted(
        [tid for tid, deg in in_deg.items() if deg == 0],
        key=lambda tid: order_index[tid],
    )
    queue: deque[str] = deque(ready)
    ordered: list[OuterTask] = []

    while queue:
        cur = queue.popleft()
        ordered.append(by_id[cur])
        newly_ready: list[str] = []
        for nxt in dependents[cur]:
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                newly_ready.append(nxt)
        if newly_ready:
            merged = sorted([*queue, *newly_ready], key=lambda tid: order_index[tid])
            queue = deque(merged)

    if len(ordered) != len(tasks):
        remaining = sorted(set(by_id.keys()) - {t.task_id for t in ordered})
        raise ValueError(f"Cyclic task dependency graph detected among tasks: {remaining}")
    return ordered


def _subtract_cost(total: EpisodeCost, already_in_matrix: EpisodeCost) -> EpisodeCost:
    """Compute non-negative residual cost = total - already_in_matrix."""
    return EpisodeCost(
        oracle_calls=max(0, total.oracle_calls - already_in_matrix.oracle_calls),
        compute_sec=max(0.0, total.compute_sec - already_in_matrix.compute_sec),
        wall_sec=max(0.0, total.wall_sec - already_in_matrix.wall_sec),
        input_tokens=max(0, total.input_tokens - already_in_matrix.input_tokens),
        output_tokens=max(0, total.output_tokens - already_in_matrix.output_tokens),
        forge_and_qual_calls=max(
            0, total.forge_and_qual_calls - already_in_matrix.forge_and_qual_calls
        ),
        meta_evolver_tokens=max(
            0, total.meta_evolver_tokens - already_in_matrix.meta_evolver_tokens
        ),
    )


_SELF_TEST_RUNNER_CODE = (
    "import importlib.util, sys\n"
    "mod_path, lib_dir = sys.argv[1], sys.argv[2]\n"
    "sys.path.insert(0, lib_dir)\n"
    "spec = importlib.util.spec_from_file_location('_metron_pregate_mod', mod_path)\n"
    "if spec is None or spec.loader is None:\n"
    "    raise ImportError(f'Cannot load module spec for {mod_path}')\n"
    "mod = importlib.util.module_from_spec(spec)\n"
    "spec.loader.exec_module(mod)\n"
    "fn = getattr(mod, 'self_test', None)\n"
    "if not callable(fn):\n"
    "    raise RuntimeError('self_test is not callable')\n"
    "res = fn()\n"
    "if res is False:\n"
    "    raise AssertionError('self_test() returned False')\n"
    "if isinstance(res, tuple) and len(res) >= 1 and res[0] is False:\n"
    "    msg = res[1] if len(res) > 1 else 'self_test() returned (False, ...)'\n"
    "    raise AssertionError(str(msg))\n"
)


def default_code_pre_gate(
    candidate_bundle: HarnessBundle,
    mutation: HarnessMutation,
    *,
    timeout_sec: float = 5.0,
) -> tuple[bool, str]:
    """Deterministic zero-LLM pre-gate for mutated Python code under code/.

    - Compile-checks (ast.parse + py_compile) every mutated .py file for
      `code_lib`, `code_orchestra`, and `metabolism_sink`.
    - When a mutated `code/lib/*.py` module defines a top-level `self_test()`,
      executes it inside an isolated short-timeout subprocess before any
      expensive LLM/oracle validation or anchor re-evaluations.
    """
    axis = mutation.mutation_axis
    if axis not in ("code_lib", "code_orchestra", "metabolism_sink"):
        return True, "ok"
    if axis == "code_lib" and str(mutation.payload.get("action", "write")).lower() == "delete":
        return True, "ok"

    target_files: list[Path] = []
    if axis == "code_orchestra":
        target_files.append(candidate_bundle.solve_path)
    elif axis == "code_lib":
        mod_name = _normalize_lib_module_name(mutation.mutation_target)
        target_files.append(candidate_bundle.lib_dir / f"{mod_name}.py")
    elif axis == "metabolism_sink":
        lib_raw = str(mutation.payload.get("lib_name", mutation.mutation_target))
        mod_name = _normalize_lib_module_name(lib_raw)
        target_files.append(candidate_bundle.lib_dir / f"{mod_name}.py")

    with tempfile.TemporaryDirectory(prefix="metron_pregate_") as tmp:
        tmp_dir = Path(tmp)
        for py_path in target_files:
            if not py_path.is_file():
                return False, f"missing_mutated_code_file: {py_path.name}"
            try:
                src = py_path.read_text(encoding="utf-8")
                tree = ast.parse(src, filename=str(py_path))
                pyc_path = tmp_dir / f"{py_path.stem}.pyc"
                py_compile.compile(str(py_path), cfile=str(pyc_path), doraise=True)
            except (SyntaxError, py_compile.PyCompileError, OSError) as exc:
                return False, f"compile_check_failed ({py_path.name}): {exc}"

            if axis in ("code_lib", "metabolism_sink"):
                has_self_test = any(
                    isinstance(node, ast.FunctionDef) and node.name == "self_test"
                    for node in tree.body
                )
                if has_self_test:
                    sub_env = {
                        "PATH": os.environ.get("PATH", ""),
                        "PYTHONDONTWRITEBYTECODE": "1",
                    }
                    try:
                        proc = subprocess.run(
                            [
                                sys.executable,
                                "-I",
                                "-B",
                                "-c",
                                _SELF_TEST_RUNNER_CODE,
                                str(py_path),
                                str(candidate_bundle.lib_dir),
                            ],
                            cwd=str(tmp_dir),
                            capture_output=True,
                            text=True,
                            timeout=float(timeout_sec),
                            env=sub_env,
                        )
                    except subprocess.TimeoutExpired:
                        return (
                            False,
                            f"self_test_timeout ({py_path.name}): exceeded {float(timeout_sec):.1f}s",
                        )
                    if proc.returncode != 0:
                        raw_err = (proc.stderr or proc.stdout or "").strip()
                        tail = raw_err[-400:] if len(raw_err) > 400 else raw_err
                        return (
                            False,
                            f"self_test_failed ({py_path.name}, rc={proc.returncode}): {tail}",
                        )

    return True, "ok"


def _aggregate_anchor_outcomes(trials: Sequence[EpisodeOutcome]) -> EpisodeOutcome:
    """Aggregate repeated anchor evaluations via majority vote on `passed` and median on `primary_score`."""
    if not trials:
        raise ValueError("_aggregate_anchor_outcomes requires at least one trial.")
    if len(trials) == 1:
        return trials[0]

    k = len(trials)
    pass_votes = sum(1 for o in trials if o.passed)
    passed = pass_votes > (k / 2.0)

    raw_scores = [float(o.primary_score) for o in trials]
    if any(not math.isfinite(s) for s in raw_scores):
        agg_score = float("nan")
    else:
        agg_score = float(statistics.median(raw_scores))

    sec_keys = list(dict.fromkeys(mk for o in trials for mk in o.secondary_metrics.keys()))
    agg_secondary: dict[str, float] = {}
    for mk in sec_keys:
        vals = [
            float(o.secondary_metrics[mk])
            for o in trials
            if mk in o.secondary_metrics and math.isfinite(float(o.secondary_metrics[mk]))
        ]
        if vals:
            agg_secondary[mk] = float(statistics.median(vals))

    if passed:
        fault_counts: dict[str, int] = {}
        for o in trials:
            for fc in dict.fromkeys(o.faults):
                fault_counts[fc] = fault_counts.get(fc, 0) + 1
        agg_faults = tuple(fc for fc, cnt in fault_counts.items() if cnt > (k / 2.0))
    else:
        failing = [o for o in trials if not o.passed] or list(trials)
        agg_faults = tuple(dict.fromkeys(fc for o in failing for fc in o.faults))

    agg_artifacts = tuple(dict.fromkeys(a for o in trials for a in o.artifacts_used))
    total_cost = EpisodeCost()
    for o in trials:
        total_cost = total_cost + o.cost

    rep = next((o for o in trials if o.passed == passed), trials[0])
    extra = dict(rep.extra)
    extra["anchor_eval_repeats"] = k
    extra["anchor_pass_votes"] = pass_votes
    extra["anchor_trial_scores"] = raw_scores

    return EpisodeOutcome(
        task_id=rep.task_id,
        gen_id=rep.gen_id,
        bundle_digest=rep.bundle_digest,
        passed=passed,
        primary_score=agg_score,
        higher_is_better=rep.higher_is_better,
        secondary_metrics=agg_secondary,
        faults=agg_faults,
        cost=total_cost,
        artifacts_used=agg_artifacts,
        privileged_feedback=dict(rep.privileged_feedback),
        extra=extra,
    )


def _episode_has_reality_failure(outcome: EpisodeOutcome) -> bool:
    """Return True iff an episode exhibits a CORE_F06 or high-fidelity failure."""
    for fc in outcome.faults:
        u = fc.strip().upper()
        if u.startswith("CORE_F06") or u in ("HIGH_FIDELITY_FAIL", "CROSS_FIDELITY_FAIL"):
            return True
    if bool(outcome.extra.get("high_fidelity_failed", False)):
        return True
    f06_diags = outcome.privileged_feedback.get("core_f06_diagnostics")
    if isinstance(f06_diags, Sequence) and not isinstance(f06_diags, (str, bytes)) and len(f06_diags) > 0:
        return True
    mf_rows = outcome.privileged_feedback.get("multifidelity_residuals")
    if isinstance(mf_rows, Sequence) and not isinstance(mf_rows, (str, bytes)):
        for row in mf_rows:
            if isinstance(row, Mapping) and bool(row.get("has_core_f06", False)):
                return True
    return False


def _is_timed_out(outcome: EpisodeOutcome) -> bool:
    """Return True if an episode terminated via subprocess/solver timeout."""
    if bool(outcome.extra.get("timed_out", False)):
        return True
    cli_tel = outcome.extra.get("cli_telemetry")
    if isinstance(cli_tel, Mapping) and bool(cli_tel.get("timed_out", False)):
        return True
    if bool(outcome.privileged_feedback.get("timed_out", False)):
        return True
    return any(str(f).strip().upper() == "SOLVER_TIMEOUT" for f in outcome.faults)


def _compute_reality_retention(outcomes: Mapping[str, EpisodeOutcome]) -> float:
    """Fraction of episodes without CORE_F06 / high-fidelity failures (defaults to 1.0)."""
    if not outcomes:
        return 1.0
    retained = sum(1 for o in outcomes.values() if not _episode_has_reality_failure(o))
    return float(retained) / float(len(outcomes))


def _outcome_domain_tag(outcome: EpisodeOutcome) -> str:
    for raw in (
        outcome.extra.get("domain"),
        outcome.privileged_feedback.get("domain"),
        outcome.privileged_feedback.get("domain_pack_id"),
    ):
        if raw:
            s = str(raw).strip().lower()
            if s:
                return s
    return ""


class OuterHarnessEngine:
    """Domain-agnostic Outer-Harness implementing bottleneck-routed single-factor evolution."""

    def __init__(
        self,
        env: TaskEnvironment,
        root_dir: Path | str,
        proposer: MetaProposer,
        regression_budget: RegressionBudget | None = None,
        sdpo_export_path: Path | str | None = None,
        max_always_chars: int = DEFAULT_MAX_ALWAYS_CHARS,
        pre_gate_fn: Callable[[HarnessBundle, HarnessMutation], tuple[bool, str]] | None = None,
        pre_gate_timeout_sec: float = 5.0,
        lightweight_episodic: bool = True,
        fast_episodic_admit: bool = False,
        max_episodic_entries: int = DEFAULT_MAX_EPISODIC_ENTRIES,
        anchor_eval_repeats: int = 1,
        journal: JournalStore | None = None,
        tool_library: str | Path | Any | None = None,
        use_unified_journal: bool = True,
        archive_max_size: int = 5,
        enable_pareto_archive: bool = True,
        timeout_aware_selection: bool = True,
        max_timeout_retries: int = 0,
    ) -> None:
        if int(anchor_eval_repeats) < 1:
            raise ValueError(
                f"anchor_eval_repeats must be >= 1, got {anchor_eval_repeats}"
            )
        if isinstance(max_timeout_retries, bool) or int(max_timeout_retries) < 0:
            raise ValueError(
                f"max_timeout_retries must be an integer >= 0, got {max_timeout_retries!r}"
            )
        if float(pre_gate_timeout_sec) <= 0.0:
            raise ValueError(
                f"pre_gate_timeout_sec must be > 0, got {pre_gate_timeout_sec}"
            )
        if int(max_episodic_entries) < 1:
            raise ValueError(
                f"max_episodic_entries must be >= 1, got {max_episodic_entries}"
            )
        if isinstance(archive_max_size, bool) or int(archive_max_size) < 1:
            raise ValueError(
                f"archive_max_size must be >= 1, got {archive_max_size}"
            )
        if isinstance(tool_library, str) and not tool_library.strip():
            raise ValueError("tool_library cannot be an empty string.")
        self.env = env
        self.root_dir = Path(root_dir).resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.proposer = proposer
        self.regression_budget = (
            regression_budget if regression_budget is not None else RegressionBudget()
        )
        self.sdpo_export_path: Path | None = (
            Path(sdpo_export_path).resolve()
            if sdpo_export_path is not None
            else (self.root_dir / "sdpo_privileged_feedback.jsonl")
        )
        self.max_always_chars = int(max_always_chars)
        self.pre_gate_fn = pre_gate_fn
        self.pre_gate_timeout_sec = float(pre_gate_timeout_sec)
        self.lightweight_episodic = bool(lightweight_episodic)
        self.fast_episodic_admit = bool(fast_episodic_admit)
        self.max_episodic_entries = int(max_episodic_entries)
        self.anchor_eval_repeats = int(anchor_eval_repeats)
        self.timeout_aware_selection = bool(timeout_aware_selection)
        self.max_timeout_retries = int(max_timeout_retries)
        self.archive_max_size = int(archive_max_size)
        self.enable_pareto_archive = bool(enable_pareto_archive)
        self.pareto_archive: ParetoArchive | None = (
            ParetoArchive(
                max_size=self.archive_max_size,
                path=self.root_dir / "pareto_archive.json",
            )
            if self.enable_pareto_archive
            else None
        )
        self._step_counter = 0
        self._gen_counter = 0

        self._owns_journal = False
        if journal is not None:
            self.journal: JournalStore | None = journal
        elif use_unified_journal:
            self.journal = JournalStore(self.root_dir / "metron_outer_journal.sqlite")
            self._owns_journal = True
        else:
            self.journal = None

        self.tool_library: Path | Any | None = (
            Path(tool_library).resolve()
            if isinstance(tool_library, (str, Path))
            else tool_library
        )
        if (
            self.tool_library is not None
            and hasattr(self.env, "tool_library")
            and getattr(self.env, "tool_library", None) is None
        ):
            setattr(self.env, "tool_library", self.tool_library)

    def close(self) -> None:
        if self._owns_journal and self.journal is not None:
            try:
                self.journal.close()
            except Exception:
                pass
            self._owns_journal = False

    def __enter__(self) -> OuterHarnessEngine:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def provenance_history(self, *, adopted_only: bool = False) -> list[dict[str, Any]]:
        """Read immutable Outer-Harness generation provenance directly from Zone C JournalStore."""
        if self.journal is None:
            return []
        return self.journal.list_outer_generations(adopted_only=adopted_only)

    def archive_frontier(self) -> list[ArchiveEntry]:
        """Return the current non-dominated Pareto frontier of verified Inner-Harness bundles."""
        if self.pareto_archive is None:
            return []
        return self.pareto_archive.frontier()

    def select_parent_bundle(
        self,
        *,
        domain: str | None = None,
        strategy: ParentSelectStrategy = "ucb",
        exploration_c: float = 0.25,
    ) -> HarnessBundle:
        """Select a parent HarnessBundle from the Pareto frontier (or active bundle if empty)."""
        if self.pareto_archive is None or len(self.pareto_archive) == 0:
            return self.load_active_bundle()
        chosen = self.pareto_archive.select_parent(
            domain=domain,
            strategy=strategy,
            exploration_c=exploration_c,
        )
        return HarnessBundle.load(chosen.bundle_dir)

    def _build_archive_entry(
        self,
        bundle: HarnessBundle,
        outcomes: Mapping[str, EpisodeOutcome],
        *,
        mutation_axis: str | None = None,
    ) -> ArchiveEntry | None:
        if not outcomes:
            return None
        vals = list(outcomes.values())
        if any(not math.isfinite(float(o.primary_score)) for o in vals):
            return None
        n = float(len(vals))
        avg_pass_rate = sum(1.0 if o.passed else 0.0 for o in vals) / n
        avg_primary_score = sum(oriented_score(o) for o in vals) / n
        mean_cost_units = sum(cost_units(o.cost) for o in vals) / n
        reality_retention = _compute_reality_retention(outcomes)
        domains = tuple(
            dict.fromkeys(d for d in (_outcome_domain_tag(o) for o in vals) if d)
        )
        return ArchiveEntry(
            bundle_digest=bundle.bundle_digest,
            gen_id=bundle.gen_id,
            bundle_dir=str(bundle.root_dir),
            avg_pass_rate=avg_pass_rate,
            avg_primary_score=avg_primary_score,
            mean_cost_units=mean_cost_units,
            reality_retention=reality_retention,
            domain_tags=domains,
            mutation_axis=str(mutation_axis or bundle.manifest.mutation_axis or "init"),
        )

    def _resolve_zone_c_digest(
        self, *outcome_maps: Mapping[str, EpisodeOutcome] | None
    ) -> str | None:
        pack = getattr(self.env, "domain_pack", None)
        if pack is not None and hasattr(pack, "compute_zone_c_digest"):
            try:
                return str(pack.compute_zone_c_digest())
            except Exception:
                pass
        for omap in outcome_maps:
            if not omap:
                continue
            for out in omap.values():
                zcd = out.privileged_feedback.get("zone_c_digest")
                if isinstance(zcd, str) and zcd:
                    return zcd
        return None

    @property
    def active_pointer_path(self) -> Path:
        return self.root_dir / "active_bundle.json"

    @property
    def failed_mutations_path(self) -> Path:
        return self.root_dir / "failed_mutations.jsonl"

    @property
    def evolution_history_path(self) -> Path:
        return self.root_dir / "evolution_history.jsonl"

    def _next_gen_id(self) -> str:
        self._gen_counter += 1
        return f"gen_{self._gen_counter:04d}"

    def _persist_active_bundle(self, bundle: HarnessBundle) -> None:
        payload = {
            "gen_id": bundle.gen_id,
            "bundle_digest": bundle.bundle_digest,
            "bundle_path": str(bundle.root_dir),
            "updated_at": utc_now_iso(),
        }
        self.active_pointer_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def load_active_bundle(self) -> HarnessBundle:
        if not self.active_pointer_path.is_file():
            raise FileNotFoundError(
                f"No active bundle pointer found at {self.active_pointer_path}. "
                "Call initialize_empty_bundle() first."
            )
        data = json.loads(self.active_pointer_path.read_text(encoding="utf-8"))
        return HarnessBundle.load(data["bundle_path"])

    def load_failed_mutations(self) -> list[dict[str, Any]]:
        if not self.failed_mutations_path.is_file():
            return []
        out: list[dict[str, Any]] = []
        for line in self.failed_mutations_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s:
                out.append(json.loads(s))
        return out

    def _log_failed_mutation(
        self,
        *,
        step_index: int,
        base_bundle: HarnessBundle,
        candidate_bundle: HarnessBundle | None,
        mutation: HarnessMutation,
        reason: str,
        regression_violations: Sequence[str] = (),
    ) -> None:
        entry = {
            "step_index": step_index,
            "base_gen_id": base_bundle.gen_id,
            "base_bundle_digest": base_bundle.bundle_digest,
            "candidate_bundle_digest": (
                candidate_bundle.bundle_digest if candidate_bundle is not None else None
            ),
            "mutation_axis": mutation.mutation_axis,
            "mutation_target": mutation.mutation_target,
            "summary": mutation.summary,
            "reason": reason,
            "regression_violations": list(regression_violations),
            "recorded_at": utc_now_iso(),
        }
        with self.failed_mutations_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")
        if self.journal is not None:
            self.journal.put_outer_failed_mutation(
                parent_bundle_digest=base_bundle.bundle_digest,
                mutation_axis=mutation.mutation_axis,
                mutation_target=mutation.mutation_target,
                reason=reason,
                payload={
                    "step_index": step_index,
                    "base_gen_id": base_bundle.gen_id,
                    "candidate_bundle_digest": (
                        candidate_bundle.bundle_digest
                        if candidate_bundle is not None
                        else None
                    ),
                    "summary": mutation.summary,
                    "regression_violations": list(regression_violations),
                },
            )

    def _log_history(
        self,
        res: EvolutionStepResult,
        *,
        regression_budget_passed: bool = True,
        fgt_pass: float | None = None,
        bwt_score: float | None = None,
        cumulative_cpg: float | None = None,
    ) -> None:
        entry = {
            "step_index": res.step_index,
            "base_gen_id": res.base_bundle.gen_id,
            "base_bundle_digest": res.base_bundle.bundle_digest,
            "candidate_gen_id": (
                res.candidate_bundle.gen_id if res.candidate_bundle is not None else None
            ),
            "candidate_bundle_digest": (
                res.candidate_bundle.bundle_digest
                if res.candidate_bundle is not None
                else None
            ),
            "active_bundle_digest": res.active_bundle.bundle_digest,
            "dominant_route": res.diagnosis.dominant_route,
            "mutation_axis": res.mutation.mutation_axis if res.mutation is not None else None,
            "mutation_target": res.mutation.mutation_target if res.mutation is not None else None,
            "adopted": res.adopted,
            "pareto_inserted": res.pareto_inserted,
            "pareto_evicted": list(res.pareto_evicted),
            "regression_budget_passed": bool(regression_budget_passed),
            "fgt_pass": fgt_pass,
            "bwt_score": bwt_score,
            "reason": res.reason,
            "regression_violations": list(res.regression_violations),
            "step_cost": res.step_cost.to_dict(),
            "recorded_at": utc_now_iso(),
        }
        with self.evolution_history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")
        if self.journal is not None:
            if res.adopted:
                rec_gen_id = res.active_bundle.gen_id
                rec_bundle_digest = res.active_bundle.bundle_digest
                rec_parent_digest: str | None = res.base_bundle.bundle_digest
            elif res.candidate_bundle is not None:
                rec_gen_id = res.candidate_bundle.gen_id
                rec_bundle_digest = res.candidate_bundle.bundle_digest
                rec_parent_digest = res.base_bundle.bundle_digest
            else:
                rec_gen_id = res.base_bundle.gen_id
                rec_bundle_digest = res.base_bundle.bundle_digest
                rec_parent_digest = res.base_bundle.manifest.parent_bundle_digest
            self.journal.put_outer_generation(
                gen_id=rec_gen_id,
                bundle_digest=rec_bundle_digest,
                parent_bundle_digest=rec_parent_digest,
                mutation_axis=(
                    res.mutation.mutation_axis if res.mutation is not None else "none"
                ),
                mutation_target=(
                    res.mutation.mutation_target if res.mutation is not None else None
                ),
                adopted=res.adopted,
                regression_budget_passed=regression_budget_passed,
                fgt_pass=fgt_pass,
                bwt_score=bwt_score,
                cumulative_cpg=cumulative_cpg,
                zone_c_digest=self._resolve_zone_c_digest(
                    res.train_outcomes,
                    res.cand_val_outcomes,
                    res.base_val_outcomes,
                    res.cand_anchor_outcomes,
                ),
                payload=entry,
            )

    def initialize_empty_bundle(self) -> HarnessBundle:
        """Create and persist the initial empty Two-Substrate Inner-Harness H_0."""
        bundle = create_empty_bundle(
            self.root_dir,
            gen_id="gen_0000",
            max_always_chars=self.max_always_chars,
        )
        self._persist_active_bundle(bundle)
        if self.journal is not None:
            self.journal.put_outer_generation(
                gen_id=bundle.gen_id,
                bundle_digest=bundle.bundle_digest,
                parent_bundle_digest=None,
                mutation_axis="init",
                mutation_target=None,
                adopted=True,
                regression_budget_passed=True,
                fgt_pass=0.0,
                bwt_score=0.0,
                cumulative_cpg=0.0,
                zone_c_digest=self._resolve_zone_c_digest(),
                payload={
                    "event_kind": "initialize_empty_bundle",
                    "bundle_path": str(bundle.root_dir),
                    "max_always_chars": self.max_always_chars,
                },
            )
        return bundle

    def _run_episode(
        self, task: OuterTask, bundle: HarnessBundle, tag: str
    ) -> EpisodeOutcome:
        workdir = self.root_dir / "episodes" / f"{tag}_{bundle.gen_id}_{task.task_id}"
        out = self.env.run_episode(task, bundle, workdir)
        if self.max_timeout_retries <= 0 or not _is_timed_out(out):
            return out
        # Bounded retry on transient timeouts with 100% honest cumulative cost billing.
        cum_cost = out.cost
        retries_used = 0
        for r_idx in range(1, self.max_timeout_retries + 1):
            retries_used = r_idx
            retry_dir = (
                self.root_dir / "episodes" / f"{tag}_retry{r_idx}_{bundle.gen_id}_{task.task_id}"
            )
            out = self.env.run_episode(task, bundle, retry_dir)
            cum_cost = cum_cost + out.cost
            if not _is_timed_out(out):
                break
        return replace(
            out,
            cost=cum_cost,
            extra={**dict(out.extra), "timeout_retries_used": retries_used},
        )

    def evolve_step(
        self,
        current_bundle: HarnessBundle,
        train_tasks: Sequence[OuterTask],
        validation_tasks: Sequence[OuterTask] = (),
        regression_anchor_tasks: Sequence[OuterTask] = (),
        *,
        fast_episodic_admit: bool | None = None,
        residual_dataset: MultiFidelityResidualDataset | None = None,
    ) -> EvolutionStepResult:
        """Run one bottleneck-routed, single-factor evolution step with regression-gated adoption."""
        self._step_counter += 1
        step_idx = self._step_counter
        step_cost = EpisodeCost()
        sdpo_written = 0

        # 1. Run current_bundle on train_tasks
        train_outcomes: dict[str, EpisodeOutcome] = {}
        for task in train_tasks:
            out = self._run_episode(task, current_bundle, f"s{step_idx:03d}_train")
            train_outcomes[task.task_id] = out
            step_cost = step_cost + out.cost

        # 2. Diagnose dominant bottleneck & allowed mutation axes
        diagnosis = diagnose(
            current_bundle,
            list(train_outcomes.values()),
            residual_dataset=residual_dataset,
        )

        # Export SDPO/OPSD privileged feedback JSONL tagged with bottleneck_route
        if self.sdpo_export_path is not None:
            for tid, out in train_outcomes.items():
                compiled = self.env.get_compiled_context(tid, current_bundle.bundle_digest)
                export_sdpo_record(self.sdpo_export_path, out, diagnosis, compiled)
                sdpo_written += 1

        if not diagnosis.allowed_axes:
            res = EvolutionStepResult(
                step_index=step_idx,
                base_bundle=current_bundle,
                candidate_bundle=None,
                active_bundle=current_bundle,
                diagnosis=diagnosis,
                mutation=None,
                adopted=False,
                reason="healthy_no_bottleneck",
                train_outcomes=train_outcomes,
                step_cost=step_cost,
                sdpo_records_written=sdpo_written,
            )
            self._log_history(res, regression_budget_passed=True, fgt_pass=0.0)
            return res

        # 3. Ask proposer for ONE single-factor HarnessMutation
        failed_mutations = self.load_failed_mutations()
        proposer_filter = getattr(self.proposer, "allowed_axes_filter", None)
        if proposer_filter is not None:
            filt_set = {str(a) for a in proposer_filter}
            eff_allowed_axes = tuple(a for a in diagnosis.allowed_axes if a in filt_set)
            if not eff_allowed_axes:
                eff_allowed_axes = tuple(str(a) for a in proposer_filter if str(a) in ALL_MUTATION_AXES)
        else:
            eff_allowed_axes = diagnosis.allowed_axes
        mutation = self.proposer.propose(
            current_bundle, diagnosis, failed_mutations, eff_allowed_axes
        )
        prop_cost = getattr(self.proposer, "last_proposal_cost", None)
        if isinstance(prop_cost, EpisodeCost):
            step_cost = step_cost + prop_cost

        if mutation is None:
            res = EvolutionStepResult(
                step_index=step_idx,
                base_bundle=current_bundle,
                candidate_bundle=None,
                active_bundle=current_bundle,
                diagnosis=diagnosis,
                mutation=None,
                adopted=False,
                reason="proposer_returned_none",
                train_outcomes=train_outcomes,
                step_cost=step_cost,
                sdpo_records_written=sdpo_written,
            )
            self._log_history(res, regression_budget_passed=True, fgt_pass=0.0)
            return res

        # Enforce bottleneck routing axis discipline (respecting explicit proposer_filter ablations)
        if mutation.mutation_axis not in eff_allowed_axes:
            reason = (
                f"disallowed_mutation_axis: proposed '{mutation.mutation_axis}' "
                f"not in routed allowed_axes {list(eff_allowed_axes)} "
                f"(dominant_route='{diagnosis.dominant_route}')"
            )
            self._log_failed_mutation(
                step_index=step_idx,
                base_bundle=current_bundle,
                candidate_bundle=None,
                mutation=mutation,
                reason=reason,
            )
            res = EvolutionStepResult(
                step_index=step_idx,
                base_bundle=current_bundle,
                candidate_bundle=None,
                active_bundle=current_bundle,
                diagnosis=diagnosis,
                mutation=mutation,
                adopted=False,
                reason=reason,
                train_outcomes=train_outcomes,
                step_cost=step_cost,
                sdpo_records_written=sdpo_written,
            )
            self._log_history(res, regression_budget_passed=False, fgt_pass=None)
            return res

        # Determine whether lightweight episodic admission applies
        fast_flag = (
            bool(fast_episodic_admit)
            if fast_episodic_admit is not None
            else self.fast_episodic_admit
        )
        use_lightweight_episodic = (
            mutation.mutation_axis == "context_episodic"
            and self.lightweight_episodic
            and (fast_flag or len(validation_tasks) == 0)
        )

        if use_lightweight_episodic:
            epi_ok, epi_msg = validate_lightweight_episodic(
                current_bundle,
                mutation,
                max_episodic_entries=self.max_episodic_entries,
            )
            if not epi_ok:
                reason = f"lightweight_episodic_rejected: {epi_msg}"
                self._log_failed_mutation(
                    step_index=step_idx,
                    base_bundle=current_bundle,
                    candidate_bundle=None,
                    mutation=mutation,
                    reason=reason,
                )
                res = EvolutionStepResult(
                    step_index=step_idx,
                    base_bundle=current_bundle,
                    candidate_bundle=None,
                    active_bundle=current_bundle,
                    diagnosis=diagnosis,
                    mutation=mutation,
                    adopted=False,
                    reason=reason,
                    train_outcomes=train_outcomes,
                    step_cost=step_cost,
                    sdpo_records_written=sdpo_written,
                )
                self._log_history(res, regression_budget_passed=False, fgt_pass=None)
                return res

        # 4. Build candidate H_cand via strict single-factor apply_mutation
        cand_gen_id = self._next_gen_id()
        try:
            cand_bundle = apply_mutation(
                current_bundle,
                mutation,
                self.root_dir,
                gen_id=cand_gen_id,
                max_episodic_entries=(
                    self.max_episodic_entries if use_lightweight_episodic else None
                ),
            )
        except ValueError as exc:
            if isinstance(exc.__cause__, SyntaxError):
                reason = f"pre_gate_failed: compile_check_failed: {exc}"
            else:
                reason = f"mutation_invariant_violation: {exc}"
            self._log_failed_mutation(
                step_index=step_idx,
                base_bundle=current_bundle,
                candidate_bundle=None,
                mutation=mutation,
                reason=reason,
            )
            res = EvolutionStepResult(
                step_index=step_idx,
                base_bundle=current_bundle,
                candidate_bundle=None,
                active_bundle=current_bundle,
                diagnosis=diagnosis,
                mutation=mutation,
                adopted=False,
                reason=reason,
                train_outcomes=train_outcomes,
                step_cost=step_cost,
                sdpo_records_written=sdpo_written,
            )
            self._log_history(res, regression_budget_passed=False, fgt_pass=None)
            return res

        # 4b. Tier-1 Cheap Deterministic Pre-Gate (compile-check + self_test + optional pre_gate_fn)
        #     Runs BEFORE any expensive LLM/oracle validation or anchor re-evaluations!
        pg_ok, pg_msg = default_code_pre_gate(
            cand_bundle,
            mutation,
            timeout_sec=self.pre_gate_timeout_sec,
        )
        if pg_ok and self.pre_gate_fn is not None:
            try:
                pg_ok, pg_msg = self.pre_gate_fn(cand_bundle, mutation)
            except Exception as exc:
                pg_ok, pg_msg = False, f"{type(exc).__name__}: {exc}"

        if not pg_ok:
            reason = f"pre_gate_failed: {pg_msg}"
            self._log_failed_mutation(
                step_index=step_idx,
                base_bundle=current_bundle,
                candidate_bundle=cand_bundle,
                mutation=mutation,
                reason=reason,
            )
            res = EvolutionStepResult(
                step_index=step_idx,
                base_bundle=current_bundle,
                candidate_bundle=cand_bundle,
                active_bundle=current_bundle,
                diagnosis=diagnosis,
                mutation=mutation,
                adopted=False,
                reason=reason,
                train_outcomes=train_outcomes,
                step_cost=step_cost,
                sdpo_records_written=sdpo_written,
            )
            self._log_history(res, regression_budget_passed=False, fgt_pass=None)
            return res

        # 4c. Lightweight Episodic Fast Admission (0 expensive anchor/validation re-evals)
        if use_lightweight_episodic:
            self._persist_active_bundle(cand_bundle)
            res = EvolutionStepResult(
                step_index=step_idx,
                base_bundle=current_bundle,
                candidate_bundle=cand_bundle,
                active_bundle=cand_bundle,
                diagnosis=diagnosis,
                mutation=mutation,
                adopted=True,
                reason="adopted_lightweight_episodic",
                train_outcomes=train_outcomes,
                step_cost=step_cost,
                sdpo_records_written=sdpo_written,
            )
            self._log_history(res, regression_budget_passed=True, fgt_pass=0.0)
            return res

        # 5. Metrological Selection Gate: evaluate base vs candidate on validation + anchor tasks
        base_cache: dict[str, EpisodeOutcome] = dict(train_outcomes)
        cand_cache: dict[str, EpisodeOutcome] = {}

        base_val: dict[str, EpisodeOutcome] = {}
        cand_val: dict[str, EpisodeOutcome] = {}
        for task in validation_tasks:
            if task.task_id in base_cache:
                base_val[task.task_id] = base_cache[task.task_id]
            else:
                b_out = self._run_episode(task, current_bundle, f"s{step_idx:03d}_bval")
                base_cache[task.task_id] = b_out
                base_val[task.task_id] = b_out
                step_cost = step_cost + b_out.cost

            if task.task_id in cand_cache:
                cand_val[task.task_id] = cand_cache[task.task_id]
            else:
                c_out = self._run_episode(task, cand_bundle, f"s{step_idx:03d}_cval")
                cand_cache[task.task_id] = c_out
                cand_val[task.task_id] = c_out
                step_cost = step_cost + c_out.cost

        base_anchors: dict[str, EpisodeOutcome] = {}
        cand_anchors: dict[str, EpisodeOutcome] = {}
        k_rep = self.anchor_eval_repeats
        for task in regression_anchor_tasks:
            if task.task_id in base_anchors:
                continue
            if k_rep == 1:
                if task.task_id in base_cache:
                    base_anchors[task.task_id] = base_cache[task.task_id]
                else:
                    b_out = self._run_episode(task, current_bundle, f"s{step_idx:03d}_banch")
                    base_cache[task.task_id] = b_out
                    base_anchors[task.task_id] = b_out
                    step_cost = step_cost + b_out.cost

                if task.task_id in cand_cache:
                    cand_anchors[task.task_id] = cand_cache[task.task_id]
                else:
                    c_out = self._run_episode(task, cand_bundle, f"s{step_idx:03d}_canch")
                    cand_cache[task.task_id] = c_out
                    cand_anchors[task.task_id] = c_out
                    step_cost = step_cost + c_out.cost
            else:
                b_trials: list[EpisodeOutcome] = []
                if task.task_id in base_cache:
                    b_trials.append(base_cache[task.task_id])
                while len(b_trials) < k_rep:
                    r_idx = len(b_trials)
                    b_out = self._run_episode(
                        task, current_bundle, f"s{step_idx:03d}_banch_r{r_idx}"
                    )
                    b_trials.append(b_out)
                    step_cost = step_cost + b_out.cost
                base_anchors[task.task_id] = _aggregate_anchor_outcomes(b_trials)

                c_trials: list[EpisodeOutcome] = []
                if task.task_id in cand_cache:
                    c_trials.append(cand_cache[task.task_id])
                while len(c_trials) < k_rep:
                    r_idx = len(c_trials)
                    c_out = self._run_episode(
                        task, cand_bundle, f"s{step_idx:03d}_canch_r{r_idx}"
                    )
                    c_trials.append(c_out)
                    step_cost = step_cost + c_out.cost
                cand_anchors[task.task_id] = _aggregate_anchor_outcomes(c_trials)

        # Check RegressionBudget on anchors AND on validation tasks (never regress already solved tasks)
        # When anchor_eval_repeats > 1 and a task appears in both validation and anchor sets
        # (e.g. during consolidation), reuse the majority-voted/median anchor aggregate so single-trial
        # jitter cannot leak through the validation regression check.
        val_base_gate = (
            {tid: base_anchors.get(tid, out) for tid, out in base_val.items()}
            if k_rep > 1
            else base_val
        )
        val_cand_gate = (
            {tid: cand_anchors.get(tid, out) for tid, out in cand_val.items()}
            if k_rep > 1
            else cand_val
        )
        anchor_ok, anchor_viols, anchor_fgt_pass, _ = check_regression_gate(
            base_anchors, cand_anchors, self.regression_budget
        )
        val_ok, val_viols, val_fgt_pass, _ = check_regression_gate(
            val_base_gate, val_cand_gate, self.regression_budget
        )
        non_finite_cand_viols: list[str] = []
        cand_timeout_viols: list[str] = []
        any_cand_timeout = False
        for scope, base_map, cand_map in (
            ("val", val_base_gate, val_cand_gate),
            ("anchor", base_anchors, cand_anchors),
        ):
            for tid, out in cand_map.items():
                if not math.isfinite(float(out.primary_score)):
                    non_finite_cand_viols.append(
                        f"{scope}:non_finite_candidate_score:{tid}={out.primary_score}"
                    )
                if self.timeout_aware_selection and _is_timed_out(out):
                    any_cand_timeout = True
                    base_ref = base_map.get(tid)
                    if base_ref is None or not _is_timed_out(base_ref):
                        cand_timeout_viols.append(f"{scope}:candidate_timed_out:{tid}")
        all_violations = list(
            dict.fromkeys(
                [
                    *non_finite_cand_viols,
                    *cand_timeout_viols,
                    *(f"anchor:{v}" for v in anchor_viols),
                    *(f"val:{v}" for v in val_viols),
                ]
            )
        )

        # Evaluate improvement on validation tasks (fallback to anchors if validation_tasks is empty)
        eval_base = val_base_gate if val_base_gate else base_anchors
        eval_cand = val_cand_gate if val_cand_gate else cand_anchors
        shared_eval_ids = [tid for tid in eval_base if tid in eval_cand]

        inconclusive_base_timeout = False
        base_timeout_ids: list[str] = []
        cand_timeout_ids: list[str] = []
        if shared_eval_ids:
            if self.timeout_aware_selection:
                clean_ids = [
                    tid
                    for tid in shared_eval_ids
                    if not _is_timed_out(eval_base[tid]) and not _is_timed_out(eval_cand[tid])
                ]
                base_timeout_ids = [
                    tid for tid in shared_eval_ids if _is_timed_out(eval_base[tid])
                ]
                cand_timeout_ids = [
                    tid for tid in shared_eval_ids if _is_timed_out(eval_cand[tid])
                ]
                verified_timeout_recovery = [
                    tid
                    for tid in base_timeout_ids
                    if not _is_timed_out(eval_cand[tid]) and eval_cand[tid].passed
                ]
                if clean_ids:
                    n_clean = len(clean_ids)
                    base_pass_c = sum(1.0 if eval_base[tid].passed else 0.0 for tid in clean_ids)
                    cand_pass_c = sum(1.0 if eval_cand[tid].passed else 0.0 for tid in clean_ids)
                    pass_denom = n_clean + len(verified_timeout_recovery)
                    pass_gain = (
                        (cand_pass_c + len(verified_timeout_recovery)) - base_pass_c
                    ) / pass_denom
                    score_gain = sum(
                        oriented_score(eval_cand[tid]) - oriented_score(eval_base[tid])
                        for tid in clean_ids
                    ) / n_clean
                    base_cost_u = sum(cost_units(eval_base[tid].cost) for tid in clean_ids)
                    cand_cost_u = sum(cost_units(eval_cand[tid].cost) for tid in clean_ids)
                    cost_improved = cand_cost_u < base_cost_u - 1e-9
                    base_reality = _compute_reality_retention(
                        {tid: eval_base[tid] for tid in clean_ids}
                    )
                    cand_reality = _compute_reality_retention(
                        {tid: eval_cand[tid] for tid in clean_ids}
                    )
                    reality_gain = cand_reality - base_reality
                elif verified_timeout_recovery and not cand_timeout_ids:
                    # Confirmed timeout elimination: candidate genuinely PASSED where base timed out.
                    pass_gain = len(verified_timeout_recovery) / len(shared_eval_ids)
                    score_gain = 0.0
                    cost_improved = False
                    reality_gain = 0.0
                else:
                    inconclusive_base_timeout = True
                    pass_gain = 0.0
                    score_gain = 0.0
                    cost_improved = False
                    reality_gain = 0.0
            else:
                base_pass = sum(
                    1.0 if eval_base[tid].passed else 0.0 for tid in shared_eval_ids
                ) / len(shared_eval_ids)
                cand_pass = sum(
                    1.0 if eval_cand[tid].passed else 0.0 for tid in shared_eval_ids
                ) / len(shared_eval_ids)
                pass_gain = cand_pass - base_pass
                score_gain = sum(
                    oriented_score(eval_cand[tid]) - oriented_score(eval_base[tid])
                    for tid in shared_eval_ids
                ) / len(shared_eval_ids)
                base_cost_u = sum(cost_units(eval_base[tid].cost) for tid in shared_eval_ids)
                cand_cost_u = sum(cost_units(eval_cand[tid].cost) for tid in shared_eval_ids)
                cost_improved = cand_cost_u < base_cost_u - 1e-9
                base_reality = _compute_reality_retention(
                    {tid: eval_base[tid] for tid in shared_eval_ids}
                )
                cand_reality = _compute_reality_retention(
                    {tid: eval_cand[tid] for tid in shared_eval_ids}
                )
                reality_gain = cand_reality - base_reality
        else:
            pass_gain = 0.0
            score_gain = 0.0
            cost_improved = False
            reality_gain = 0.0

        context_shrunk = cand_bundle.context_total_chars() < current_bundle.context_total_chars()
        tools_shrunk = len(cand_bundle.load_tools_index()) < len(current_bundle.load_tools_index())
        triggers_shrunk = len(cand_bundle.load_triggers()) < len(current_bundle.load_triggers())
        metabolism_leaner = mutation.mutation_axis in METABOLISM_AXES and (
            context_shrunk or tools_shrunk or triggers_shrunk
        )

        # 6. Adopt or Rollback (plus Pareto Frontier Archive maintenance)
        reg_gate_passed = bool(
            (anchor_ok and val_ok)
            and (not non_finite_cand_viols)
            and (not cand_timeout_viols)
            and math.isfinite(score_gain)
        )
        adopted = False
        if not reg_gate_passed:
            if not all_violations:
                all_violations.append(f"non_finite_score_gain:{score_gain}")
            reason = "regression_budget_violated: " + "; ".join(all_violations)
        elif inconclusive_base_timeout:
            reason = (
                f"inconclusive_base_timeout "
                f"(base_timed_out={base_timeout_ids}, cand_timed_out={cand_timeout_ids})"
            )
        elif pass_gain > 1e-12:
            adopted = True
            reason = f"adopted_pass_rate_gain (+{pass_gain:.4f}, score_gain={score_gain:+.4f})"
        elif score_gain > 1e-12 and pass_gain >= -1e-12:
            adopted = True
            reason = f"adopted_primary_score_gain ({score_gain:+.4f})"
        elif pass_gain >= -1e-12 and score_gain >= -1e-12 and reality_gain > 1e-12:
            adopted = True
            reason = f"adopted_reality_retention_gain ({reality_gain:+.4f})"
        elif pass_gain >= -1e-12 and score_gain >= -1e-12 and (cost_improved or metabolism_leaner):
            adopted = True
            if metabolism_leaner:
                reason = (
                    f"adopted_metabolism_efficiency "
                    f"(context_chars {current_bundle.context_total_chars()}->"
                    f"{cand_bundle.context_total_chars()})"
                )
            else:
                reason = "adopted_cost_efficiency_gain"
        else:
            reason = (
                f"no_metrological_improvement "
                f"(pass_gain={pass_gain:+.4f}, score_gain={score_gain:+.4f})"
            )

        pareto_inserted = False
        pareto_evicted: list[str] = []
        if (
            reg_gate_passed
            and (not any_cand_timeout)
            and (not inconclusive_base_timeout)
            and self.pareto_archive is not None
        ):
            base_eval_all = {**base_anchors, **val_base_gate}
            cand_eval_all = {**cand_anchors, **val_cand_gate}
            shared_all_ids = [tid for tid in base_eval_all if tid in cand_eval_all]
            all_cost_improved = False
            all_reality_gain = 0.0
            if shared_all_ids:
                all_cost_improved = (
                    sum(cost_units(cand_eval_all[tid].cost) for tid in shared_all_ids)
                    < sum(cost_units(base_eval_all[tid].cost) for tid in shared_all_ids) - 1e-9
                )
                all_reality_gain = _compute_reality_retention(
                    {tid: cand_eval_all[tid] for tid in shared_all_ids}
                ) - _compute_reality_retention(
                    {tid: base_eval_all[tid] for tid in shared_all_ids}
                )
            has_axis_gain = (
                adopted
                or pass_gain > 1e-12
                or score_gain > 1e-12
                or cost_improved
                or all_cost_improved
                or reality_gain > 1e-12
                or all_reality_gain > 1e-12
            )
            if has_axis_gain:
                cand_entry = self._build_archive_entry(
                    cand_bundle,
                    cand_eval_all,
                    mutation_axis=mutation.mutation_axis,
                )
                if cand_entry is not None:
                    pareto_inserted, pareto_evicted = self.pareto_archive.try_insert(cand_entry)

        if adopted:
            active_bundle = cand_bundle
            self._persist_active_bundle(cand_bundle)
        elif pareto_inserted:
            active_bundle = current_bundle
            reason = (
                f"archived_pareto_non_dominated "
                f"(pass_gain={pass_gain:+.4f}, score_gain={score_gain:+.4f}, "
                f"reality_gain={reality_gain:+.4f})"
            )
        else:
            active_bundle = current_bundle
            self._log_failed_mutation(
                step_index=step_idx,
                base_bundle=current_bundle,
                candidate_bundle=cand_bundle,
                mutation=mutation,
                reason=reason,
                regression_violations=all_violations,
            )

        step_fgt_pass = max(float(anchor_fgt_pass), float(val_fgt_pass))
        shared_anchor_ids = [tid for tid in base_anchors if tid in cand_anchors]
        step_bwt_score: float | None = None
        if shared_anchor_ids:
            deltas = [
                oriented_score(cand_anchors[tid]) - oriented_score(base_anchors[tid])
                for tid in shared_anchor_ids
            ]
            if all(math.isfinite(d) for d in deltas):
                step_bwt_score = sum(deltas) / len(deltas)

        res = EvolutionStepResult(
            step_index=step_idx,
            base_bundle=current_bundle,
            candidate_bundle=cand_bundle,
            active_bundle=active_bundle,
            diagnosis=diagnosis,
            mutation=mutation,
            adopted=adopted,
            reason=reason,
            train_outcomes=train_outcomes,
            base_val_outcomes=base_val,
            cand_val_outcomes=cand_val,
            base_anchor_outcomes=base_anchors,
            cand_anchor_outcomes=cand_anchors,
            regression_violations=all_violations,
            step_cost=step_cost,
            sdpo_records_written=sdpo_written,
            pareto_inserted=pareto_inserted,
            pareto_evicted=pareto_evicted,
        )
        self._log_history(
            res,
            regression_budget_passed=reg_gate_passed,
            fgt_pass=step_fgt_pass,
            bwt_score=step_bwt_score,
        )
        return res

    def run_continual_curriculum(
        self,
        tasks: Sequence[OuterTask],
        *,
        regression_window: int = 2,
        consolidate_every: int = 3,
    ) -> CurriculumReport:
        """Execute a dependency-ordered continual curriculum and compute exact LongHorizonMetrics."""
        ordered_tasks = _toposort_tasks(tasks)
        initial_bundle = self.initialize_empty_bundle()

        # 1. Record apples-to-apples cold-start baseline under H_0
        cold_start_outcomes: dict[str, EpisodeOutcome] = {}
        for task in ordered_tasks:
            cold_start_outcomes[task.task_id] = self._run_episode(
                task, initial_bundle, "cold_start"
            )

        current_bundle = initial_bundle
        steps: list[EvolutionStepResult] = []
        eval_matrix: list[dict[str, EpisodeOutcome]] = []
        total_spent_cost = EpisodeCost()
        # Track outcomes already placed into eval_matrix so cost accounting is exact (no double counting)
        placed_keys: set[tuple[str, str]] = set()
        seen_tasks: list[OuterTask] = []

        def _zero_cost_mirror(outcome: EpisodeOutcome) -> EpisodeOutcome:
            return replace(outcome, cost=EpisodeCost())

        for idx, task in enumerate(ordered_tasks):
            anchors = (
                ordered_tasks[max(0, idx - int(regression_window)) : idx]
                if int(regression_window) > 0
                else []
            )
            step_res = self.evolve_step(
                current_bundle,
                train_tasks=[task],
                validation_tasks=[task],
                regression_anchor_tasks=anchors,
            )
            steps.append(step_res)
            total_spent_cost = total_spent_cost + step_res.step_cost

            # Record pre-evolution zero-shot first encounter of this unseen task (for honest FWT & BWT)
            pre_outcome = step_res.train_outcomes[task.task_id]
            pre_key = (pre_outcome.bundle_digest, task.task_id)
            if pre_key in placed_keys:
                eval_matrix.append({task.task_id: _zero_cost_mirror(pre_outcome)})
            else:
                placed_keys.add(pre_key)
                eval_matrix.append({task.task_id: pre_outcome})

            current_bundle = step_res.active_bundle
            seen_tasks.append(task)

            # Record post-step row for current task & checked anchors under active_bundle
            post_row: dict[str, EpisodeOutcome] = {}
            post_sources: dict[str, EpisodeOutcome] = (
                {**step_res.cand_anchor_outcomes, **step_res.cand_val_outcomes}
                if step_res.adopted
                else {**step_res.base_anchor_outcomes, **step_res.base_val_outcomes}
            )
            if task.task_id not in post_sources:
                post_sources[task.task_id] = pre_outcome
            for tid, out in post_sources.items():
                key = (out.bundle_digest, tid)
                if key in placed_keys:
                    post_row[tid] = _zero_cost_mirror(out)
                else:
                    placed_keys.add(key)
                    post_row[tid] = out
            eval_matrix.append(post_row)

            # Periodic metrological offline consolidation (code sinking & pruning over multi-task window)
            if int(consolidate_every) > 0 and (idx + 1) % int(consolidate_every) == 0:
                cons_res = self.evolve_step(
                    current_bundle,
                    train_tasks=list(seen_tasks),
                    validation_tasks=list(seen_tasks),
                    regression_anchor_tasks=list(seen_tasks),
                )
                steps.append(cons_res)
                total_spent_cost = total_spent_cost + cons_res.step_cost
                current_bundle = cons_res.active_bundle

                cons_sources = (
                    cons_res.cand_val_outcomes
                    if cons_res.adopted
                    else cons_res.base_val_outcomes or cons_res.train_outcomes
                )
                if cons_sources:
                    cons_row: dict[str, EpisodeOutcome] = {}
                    for tid, out in cons_sources.items():
                        key = (out.bundle_digest, tid)
                        if key in placed_keys:
                            cons_row[tid] = _zero_cost_mirror(out)
                        else:
                            placed_keys.add(key)
                            cons_row[tid] = out
                    eval_matrix.append(cons_row)

        # Final comprehensive evaluation of final_bundle across ALL tasks in curriculum
        # (ensures exact BWT & FGT over every task in the stream)
        final_row: dict[str, EpisodeOutcome] = {}
        for task in ordered_tasks:
            out = self._run_episode(task, current_bundle, "final_eval")
            total_spent_cost = total_spent_cost + out.cost
            final_row[task.task_id] = out
        eval_matrix.append(final_row)

        matrix_cost = EpisodeCost()
        for row in eval_matrix:
            for out in row.values():
                matrix_cost = matrix_cost + out.cost
        residual_cost = _subtract_cost(total_spent_cost, matrix_cost)

        metrics = compute_long_horizon_metrics(
            eval_matrix,
            cold_start_outcomes=cold_start_outcomes,
            regression_budget=self.regression_budget,
            extra_costs=(residual_cost,),
        )

        adopted_count = sum(1 for s in steps if s.adopted)
        rejected_count = sum(1 for s in steps if not s.adopted)

        if self.journal is not None:
            self.journal.put_outer_generation(
                gen_id=current_bundle.gen_id,
                bundle_digest=current_bundle.bundle_digest,
                parent_bundle_digest=initial_bundle.bundle_digest,
                mutation_axis="curriculum_summary",
                mutation_target=f"curriculum:{len(ordered_tasks)}_tasks",
                adopted=bool(metrics.regression_budget_passed),
                regression_budget_passed=bool(metrics.regression_budget_passed),
                fgt_pass=metrics.pass_forgetting_fgt,
                bwt_score=metrics.bwt_score,
                cumulative_cpg=metrics.cumulative_cpg,
                zone_c_digest=self._resolve_zone_c_digest(final_row),
                payload={
                    "event_kind": "curriculum_summary",
                    "task_ids": [t.task_id for t in ordered_tasks],
                    "adopted_steps": adopted_count,
                    "rejected_steps": rejected_count,
                    "metrics": metrics.to_dict(),
                },
            )

        return CurriculumReport(
            initial_bundle=initial_bundle,
            final_bundle=current_bundle,
            steps=steps,
            eval_matrix=eval_matrix,
            cold_start_outcomes=cold_start_outcomes,
            metrics=metrics,
            adopted_steps=adopted_count,
            rejected_steps=rejected_count,
            sdpo_export_path=self.sdpo_export_path,
        )
